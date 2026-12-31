// orbbec-uvc-capture: native AVFoundation capture bridge for the Orbbec Astra Pro
// UVC RGB camera (2bc5:0501). OpenCV's AVFoundation backend returns black frames
// for this camera on Intel macOS, while AVCaptureVideoDataOutput works natively.
//
// Usage:
//   orbbec-uvc-capture --list
//   orbbec-uvc-capture [--width 640] [--height 480] [--fps 30] [--quality 0.85] [--device <index|uniqueID>] [--raw]
//
// Stdout binary protocol (when capturing):
//   4-byte big-endian payload length + JPEG bytes (default) or BGRA rows (--raw, bottom-up as delivered).
// Stderr carries human-readable logs.

import AVFoundation
import CoreImage
import CoreMedia
import Foundation
import ImageIO
import UniformTypeIdentifiers

func log(_ s: String) {
    FileHandle.standardError.write(("[uvc-capture] " + s + "\n").data(using: .utf8)!)
}

struct Options {
    var list = false
    var width = 640
    var height = 480
    var fps = 30.0
    var quality = 0.85
    var device: String? = nil
    var raw = false
    var maxFrames = 0
    var useFormat = true
}

func parseArgs() -> Options {
    var o = Options()
    var args = Array(CommandLine.arguments.dropFirst())
    while !args.isEmpty {
        let a = args.removeFirst()
        switch a {
        case "--list": o.list = true
        case "--raw": o.raw = true
        case "--width": if let v = args.first, let n = Int(v) { o.width = n; args.removeFirst() }
        case "--height": if let v = args.first, let n = Int(v) { o.height = n; args.removeFirst() }
        case "--fps": if let v = args.first, let n = Double(v) { o.fps = n; args.removeFirst() }
        case "--quality": if let v = args.first, let n = Double(v) { o.quality = n; args.removeFirst() }
        case "--device": if let v = args.first { o.device = v; args.removeFirst() }
        case "--max-frames": if let v = args.first, let n = Int(v) { o.maxFrames = n; args.removeFirst() }
        case "--no-format": o.useFormat = false
        default: break
        }
    }
    return o
}

let opts = parseArgs()
let devices = AVCaptureDevice.devices(for: .video)

if opts.list {
    for (i, d) in devices.enumerated() {
        let item: [String: Any] = [
            "index": i, "name": d.localizedName, "model_id": d.modelID, "unique_id": d.uniqueID,
        ]
        if let data = try? JSONSerialization.data(withJSONObject: item),
           let line = String(data: data, encoding: .utf8) {
            print(line)
        }
    }
    exit(0)
}

func isAstra(_ d: AVCaptureDevice) -> Bool {
    let uid = d.uniqueID.lowercased()
    let model = d.modelID.lowercased()
    let name = d.localizedName.lowercased()
    return uid.contains("2bc50501") || (model.contains("11205") && model.contains("1281"))
        || name.contains("astra pro")
}

let chosen: AVCaptureDevice?
if let spec = opts.device {
    if let idx = Int(spec), idx >= 0, idx < devices.count {
        chosen = devices[idx]
    } else {
        chosen = devices.first { $0.uniqueID == spec }
    }
} else {
    chosen = devices.first(where: isAstra)
}
guard let device = chosen else {
    log("no matching video capture device found")
    exit(2)
}
log("device: \(device.localizedName) [\(device.modelID)] \(device.uniqueID)")

let session = AVCaptureSession()
session.beginConfiguration()
// Use the device's active format; we select an explicit format below.
do {
    let input = try AVCaptureDeviceInput(device: device)
    guard session.canAddInput(input) else { log("cannot add input"); exit(3) }
    session.addInput(input)
} catch {
    log("input error: \(error)")
    exit(3)
}

// Select the best format matching the requested dimensions and frame rate.
var bestFormat: AVCaptureDevice.Format? = nil
var bestScore = -1.0
for f in device.formats {
    let dims = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
    if Int(dims.width) != opts.width || Int(dims.height) != opts.height { continue }
    let subtype = f.formatDescription.mediaSubType
    let subtypeStr = String(format: "%c%c%c%c",
        (subtype.rawValue >> 24) & 0xff, (subtype.rawValue >> 16) & 0xff,
        (subtype.rawValue >> 8) & 0xff, subtype.rawValue & 0xff)
    let fpsOK = f.videoSupportedFrameRateRanges.contains { opts.fps >= $0.minFrameRate - 0.5 && opts.fps <= $0.maxFrameRate + 0.5 }
    var score = fpsOK ? 10.0 : 0.0
    if subtypeStr == "420v" { score += 2.0 } else if subtypeStr == "yuvs" { score += 1.0 }
    if score > bestScore { bestScore = score; bestFormat = f }
}
if let f = bestFormat, opts.useFormat {
    do {
        try device.lockForConfiguration()
        device.activeFormat = f
        // Use the exact frame duration advertised by the format (e.g. 30.00003 fps),
        // otherwise AVFoundation raises NSInvalidArgumentException.
        let range = f.videoSupportedFrameRateRanges.first {
            opts.fps >= $0.minFrameRate - 0.5 && opts.fps <= $0.maxFrameRate + 0.5
        } ?? f.videoSupportedFrameRateRanges.first
        if let range = range {
            device.activeVideoMinFrameDuration = range.minFrameDuration
            device.activeVideoMaxFrameDuration = range.minFrameDuration
        }
        device.unlockForConfiguration()
        log("format set: \(opts.width)x\(opts.height) @ \(range?.minFrameRate ?? 0) fps")
    } catch {
        log("lockForConfiguration failed: \(error)")
    }
} else {
    log("requested format \(opts.width)x\(opts.height) not found; using device default")
}
session.commitConfiguration()

let output = AVCaptureVideoDataOutput()
output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
output.alwaysDiscardsLateVideoFrames = true

let queue = DispatchQueue(label: "orbbec.uvc.capture")
let ciContext = CIContext(options: [.useSoftwareRenderer: false])
let colorSpace = CGColorSpaceCreateDeviceRGB()
let stdoutHandle = FileHandle.standardOutput
let writeLock = NSLock()
var frameCount = 0

final class Delegate: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        frameCount += 1
        if frameCount == 1 {
            log("buffer dims: \(CVPixelBufferGetWidth(pb))x\(CVPixelBufferGetHeight(pb)) fmt \(CVPixelBufferGetPixelFormatType(pb))")
        }
        var payload: Data
        if opts.raw {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
            var out = Data(capacity: w * h * 4)
            for y in 0..<h {
                out.append(Data(bytes: base.advanced(by: y * bpr), count: w * 4))
            }
            payload = out
        } else {
            let ci = CIImage(cvPixelBuffer: pb)
            guard let cg = ciContext.createCGImage(ci, from: ci.extent) else { return }
            let data = NSMutableData()
            guard let dest = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else { return }
            let props: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: opts.quality]
            CGImageDestinationAddImage(dest, cg, props as CFDictionary)
            guard CGImageDestinationFinalize(dest) else { return }
            payload = data as Data
        }
        var len = UInt32(payload.count).bigEndian
        let header = Data(bytes: &len, count: 4)
        writeLock.lock()
        stdoutHandle.write(header)
        stdoutHandle.write(payload)
        writeLock.unlock()
        if opts.maxFrames > 0 && frameCount >= opts.maxFrames {
            log("captured \(frameCount) frames; exiting")
            exit(0)
        }
    }
}

let delegate = Delegate()
output.setSampleBufferDelegate(delegate, queue: queue)
guard session.canAddOutput(output) else { log("cannot add output"); exit(4) }
session.addOutput(output)
session.startRunning()
log("capture running")
dispatchMain()
