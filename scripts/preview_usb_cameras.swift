// Local focus previews bound to USB unique IDs, never volatile camera indices.
import AppKit
import AVFoundation

struct CameraBinding: Decodable { let role: String; let unique_id: String }
struct CameraConfig: Decodable { let cameras: [String: CameraBinding] }

final class PreviewView: NSView {
    let preview: AVCaptureVideoPreviewLayer
    init(session: AVCaptureSession) {
        preview = AVCaptureVideoPreviewLayer(session: session)
        super.init(frame: NSRect(x: 0, y: 0, width: 640, height: 480))
        wantsLayer = true
        preview.videoGravity = .resizeAspect
        layer?.addSublayer(preview)
    }
    required init?(coder: NSCoder) { fatalError("Not used") }
    override func layout() { super.layout(); preview.frame = bounds }
}

final class CameraPreview: NSObject, NSWindowDelegate {
    let session = AVCaptureSession()
    let window: NSWindow
    init(uid: String, label: String, x: CGFloat) throws {
        guard let device = AVCaptureDevice.devices(for: .video).first(where: { $0.uniqueID == uid }) else {
            throw NSError(domain: "CameraPreview", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "USB camera missing: \(uid)"])
        }
        let input = try AVCaptureDeviceInput(device: device)
        session.beginConfiguration()
        if session.canSetSessionPreset(.vga640x480) { session.sessionPreset = .vga640x480 }
        guard session.canAddInput(input) else {
            throw NSError(domain: "CameraPreview", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Cannot open USB camera: \(uid)"])
        }
        session.addInput(input)
        session.commitConfiguration()
        window = NSWindow(contentRect: NSRect(x: x, y: 200, width: 640, height: 480),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        super.init()
        window.title = "SO101 \(label) | \(device.localizedName) | \(uid)"
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.contentView = PreviewView(session: session)
        window.makeKeyAndOrderFront(nil)
        session.startRunning()
        FileHandle.standardError.write(Data("OPENED \(label): \(device.localizedName) uid=\(device.uniqueID) running=\(session.isRunning)\n".utf8))
    }
    func windowWillClose(_ notification: Notification) { session.stopRunning() }
}

final class PreviewApp: NSObject, NSApplicationDelegate {
    var previews: [CameraPreview] = []
    func applicationDidFinishLaunching(_ notification: Notification) {
        do {
            let path = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : (ProcessInfo.processInfo.environment["SO101_CAMERA_CONFIG"] ?? "configs/so101_cameras_macos.json")
            let config = try JSONDecoder().decode(CameraConfig.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
            for (index, key) in ["camera2", "camera1"].enumerated() {
                guard let binding = config.cameras[key] else {
                    throw NSError(domain: "CameraPreview", code: 3,
                                  userInfo: [NSLocalizedDescriptionKey: "Missing camera binding: \(key)"])
                }
                previews.append(try CameraPreview(uid: binding.unique_id,
                    label: "\(binding.role.capitalized) / \(key)", x: CGFloat(40 + index * 680)))
            }
            NSApp.activate(ignoringOtherApps: true)
        } catch {
            FileHandle.standardError.write(Data("Preview failed: \(error)\n".utf8))
            NSApp.terminate(nil)
        }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) {
        for preview in previews { preview.session.stopRunning() }
    }
}

let app = NSApplication.shared
let delegate = PreviewApp()
app.setActivationPolicy(.regular)
app.delegate = delegate
app.run()
