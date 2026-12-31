import AVFoundation
import Foundation

// Lists AVFoundation video devices in the same order OpenCV's AVFoundation
// backend enumerates them (`+[AVCaptureDevice devicesWithMediaType:]`).
// Output: one JSON object per line: {"index": 0, "name": "...", "model_id": "...", "unique_id": "..."}
let devices = AVCaptureDevice.devices(for: .video)
for (index, device) in devices.enumerated() {
    let item: [String: Any] = [
        "index": index,
        "name": device.localizedName,
        "model_id": device.modelID,
        "unique_id": device.uniqueID,
    ]
    if let data = try? JSONSerialization.data(withJSONObject: item),
       let line = String(data: data, encoding: .utf8) {
        print(line)
    }
}
