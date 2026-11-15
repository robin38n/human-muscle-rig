// Decodable views of the three JSON inputs. Only the fields rkcheck needs.
import Foundation

struct Metadata: Decodable {
    struct Palette: Decodable {
        let cells, cellPixels, rows, width, height: Int
        let shadeMin: Double
        let isolateShadeMin: Double
    }
    struct Layer: Decodable {
        let id: String
        let index: Int
        let usdPrim: String
        let defaultColor: [Int]
        let cells: [Int]
    }
    struct Joint: Decodable { let name, path: String }
    struct Clip: Decodable {
        let name: String
        let duration: Double
        let fps: Int
        let usdStart, usdEnd: Double
        let usdFile: String
    }
    /// A static pose: rotations (x, y, z, w) of the joints that leave the rest pose, by joint name.
    struct Pose: Decodable {
        let rootTranslation: [Float]
        let rotations: [String: [Float]]
    }
    let palette: Palette
    let layers: [Layer]
    let joints: [Joint]
    let clips: [Clip]
    let poses: [String: Pose]

    func clip(named name: String) -> Clip? { clips.first { $0.name == name } }
    func layer(ofCell cell: Int) -> Layer? { layers.first { $0.cells[0] <= cell && cell <= $0.cells[1] } }
}

struct Shots: Decodable {
    struct View: Decodable { let azimuth, elevation: Double }
    struct Frame: Decodable { let center: [Float]; let height: Float }
    struct Shot: Decodable {
        let name: String
        let pose: String?
        let clip: String?
        let time: Double
        let view: View
        let mode: String
        let highlightCells: [Int]
        let frame: Frame
    }
    let size: [Int]
    let highlightColor: [Int]
    let xrayOpacity: Float
    let shots: [Shot]
}

struct Reference: Decodable {
    struct JointSample: Decodable {
        let clip: String
        let time: Double
        let rotations: [[Float]]
        let rootTranslation: [Float]
    }
    let tolerance: Double
    let jointNames: [String]
    let jointSamples: [JointSample]
}

func loadJSON<T: Decodable>(_ type: T.Type, _ path: String) throws -> T {
    try JSONDecoder().decode(T.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
}
