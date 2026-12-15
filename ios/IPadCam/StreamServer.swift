import Foundation
import Network

/// TCP server on the iPad (I5). Wire format per PRD section 5:
///   "IPCM" + uint32 big-endian length + JPEG bytes.
/// One client at a time; a new client replaces the old one.
/// Latest-frame-only backpressure: if a send is still in flight, new frames
/// are dropped instead of queued.
final class StreamServer {
    /// Called (on the server queue) when a client connects / disconnects.
    var onClientChange: ((Bool) -> Void)?
    /// Called (on the server queue) for each control JSON object received.
    var onControl: (([String: Any]) -> Void)?
    /// Called with human-readable problems.
    var onError: ((String) -> Void)?

    private let port: NWEndpoint.Port
    private let queue = DispatchQueue(label: "ipadcam.server")

    // Only touched on `queue`.
    private var listener: NWListener?
    private var connection: NWConnection?
    private var receiveBuffer = Data()
    private var running = false

    // Shared with the camera's video queue.
    private let lock = NSLock()
    private var hasClient = false
    private var sendInFlight = false
    private var sentCount = 0

    private static let maxControlBuffer = 64 * 1024

    init(port: UInt16) {
        self.port = NWEndpoint.Port(rawValue: port) ?? 5000
    }

    // MARK: - Public API

    func start() {
        queue.async {
            self.running = true
            if self.listener == nil {
                self.startListener()
            }
        }
    }

    /// Tear down and listen again (used when the app returns to the foreground).
    func restart() {
        queue.async {
            self.running = true
            self.connection?.cancel()
            self.connection = nil
            self.setClient(false)
            self.listener?.cancel()
            self.listener = nil
            self.startListener()
        }
    }

    /// True when a client is connected and no send is in flight.
    func isReadyForFrame() -> Bool {
        lock.lock()
        let ready = hasClient && !sendInFlight
        lock.unlock()
        return ready
    }

    /// Returns how many frames were sent since the last call, and resets it.
    func takeSentCount() -> Int {
        lock.lock()
        let n = sentCount
        sentCount = 0
        lock.unlock()
        return n
    }

    /// Send one JPEG frame. Safe to call from any queue. Drops the frame if the
    /// previous one is still being sent.
    func send(jpeg: Data) {
        lock.lock()
        if !hasClient || sendInFlight {
            lock.unlock()
            return
        }
        sendInFlight = true
        lock.unlock()

        let n = UInt32(jpeg.count)
        var packet = Data(capacity: jpeg.count + 8)
        packet.append(contentsOf: [0x49, 0x50, 0x43, 0x4D]) // "IPCM"
        packet.append(contentsOf: [
            UInt8((n >> 24) & 0xFF),
            UInt8((n >> 16) & 0xFF),
            UInt8((n >> 8) & 0xFF),
            UInt8(n & 0xFF),
        ])
        packet.append(jpeg)

        queue.async {
            guard let conn = self.connection else {
                self.finishSend(success: false)
                return
            }
            conn.send(content: packet, completion: .contentProcessed { [weak self] error in
                self?.finishSend(success: error == nil)
            })
        }
    }

    // MARK: - Listener (queue only)

    private func startListener() {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        let params = NWParameters(tls: nil, tcp: tcp)
        params.allowLocalEndpointReuse = true

        let newListener: NWListener
        do {
            newListener = try NWListener(using: params, on: port)
        } catch {
            onError?("Cannot listen on port \(port.rawValue): \(error.localizedDescription)")
            retryListenerLater()
            return
        }

        newListener.newConnectionHandler = { [weak self] conn in
            self?.accept(conn)
        }
        newListener.stateUpdateHandler = { [weak self, weak newListener] state in
            guard let self = self else { return }
            switch state {
            case .failed(let error):
                self.onError?("Listener failed: \(error.localizedDescription)")
                newListener?.cancel()
                if self.listener === newListener {
                    self.listener = nil
                    self.retryListenerLater()
                }
            default:
                break
            }
        }
        listener = newListener
        newListener.start(queue: queue)
    }

    private func retryListenerLater() {
        queue.asyncAfter(deadline: .now() + 1.0) {
            if self.running && self.listener == nil {
                self.startListener()
            }
        }
    }

    // MARK: - Connection (queue only)

    private func accept(_ conn: NWConnection) {
        if let old = connection {
            old.cancel() // a new client replaces the old one
        }
        connection = conn
        receiveBuffer = Data()
        lock.lock()
        sendInFlight = false
        lock.unlock()

        conn.stateUpdateHandler = { [weak self, weak conn] state in
            guard let self = self, let conn = conn else { return }
            switch state {
            case .ready:
                if self.connection === conn {
                    self.setClient(true)
                    self.receive(on: conn)
                }
            case .failed(_), .waiting(_):
                conn.cancel()
                self.connectionEnded(conn)
            case .cancelled:
                self.connectionEnded(conn)
            default:
                break
            }
        }
        conn.start(queue: queue)
    }

    private func connectionEnded(_ conn: NWConnection) {
        if connection === conn {
            connection = nil
            receiveBuffer = Data()
            setClient(false)
        }
    }

    private func receive(on conn: NWConnection) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 4096) { [weak self] data, _, isComplete, error in
            guard let self = self else { return }
            if let data = data, !data.isEmpty, self.connection === conn {
                self.handleIncoming(data)
            }
            if isComplete || error != nil {
                conn.cancel()
                return
            }
            self.receive(on: conn)
        }
    }

    /// I10: split incoming bytes into JSON lines.
    private func handleIncoming(_ data: Data) {
        receiveBuffer.append(data)
        while let newline = receiveBuffer.firstIndex(of: 0x0A) {
            let line = receiveBuffer.subdata(in: receiveBuffer.startIndex..<newline)
            receiveBuffer.removeSubrange(receiveBuffer.startIndex...newline)
            if line.isEmpty { continue }
            if let object = try? JSONSerialization.jsonObject(with: line, options: []),
               let dict = object as? [String: Any] {
                onControl?(dict)
            }
        }
        if receiveBuffer.count > StreamServer.maxControlBuffer {
            receiveBuffer = Data()
        }
    }

    // MARK: - Shared state

    private func setClient(_ connected: Bool) {
        lock.lock()
        let changed = hasClient != connected
        hasClient = connected
        if !connected { sendInFlight = false }
        lock.unlock()
        if changed {
            onClientChange?(connected)
        }
    }

    private func finishSend(success: Bool) {
        lock.lock()
        sendInFlight = false
        if success { sentCount += 1 }
        lock.unlock()
    }
}
