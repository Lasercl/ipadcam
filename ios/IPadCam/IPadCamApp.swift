import SwiftUI
import UIKit

@main
struct IPadCamApp: App {
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
                .onAppear {
                    // I7: keep the screen awake while the app is open.
                    UIApplication.shared.isIdleTimerDisabled = true
                }
        }
    }
}
