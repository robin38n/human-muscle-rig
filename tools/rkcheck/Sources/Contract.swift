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
        let moreCells: [[Int]]?  // further ranges, each first and last
        let cover: Bool?

        /// Every cell of the layer's ranges.
        var allCells: Set<Int> { Set(([cells] + (moreCells ?? [])).flatMap { Array($0[0]...$0[1]) }) }
    }
    struct Structure: Decodable {
        let id: String
        let cell: Int
        let defaultColor: [Int]?  // where it is not its layer's
        let surface: [String]?  // the fasciae it lies under, which take its highlight or role in the normal view
    }
    /// Where `deep` structures show through the surface of the `covering` one, in the cell `cell`
    /// (docs/INTEGRATION.md "Patches").
    struct Patch: Decodable {
        let cell: Int
        let covering: String
        let deep: [String]
        let variants: [String]
    }
    /// The lighter model: one part, double-sided, normal view only.
    struct Lite: Decodable {
        struct Files: Decodable {
            let glb, glbMeshopt, usdz: String
            let usdzNoClips: String?  // the same without the examples' timeline
        }
        struct Layer: Decodable {
            let id: String
            let index: Int
            let usdPrim: String
        }
        let files: Files
        let layers: [Layer]
        let modes: [String]
        let doubleSided: Bool
    }
    struct Variants: Decodable { let lite: Lite? }
    /// `motion`: the examples as a motion file, beside the metadata.
    struct Files: Decodable { let motion: String }
    struct Joint: Decodable {
        let name, path: String
        let dof: [String: [Float]]  // the axis of each named rotation
    }
    struct Clip: Decodable {
        let name: String
        let duration: Double
        let fps, frames: Int
        let loop: Bool
        let usdStart, usdEnd: Double
        let usdFile: String
        let dataFile: String
        let setup: String?
        let holds: [TimedHold]?
    }
    /// A static pose: rotations (x, y, z, w) of the joints that leave the rest pose, by joint name.
    struct Pose: Decodable {
        let rootTranslation: [Float]
        let rotations: [String: [Float]]
        let setup: String?
        let hold: [String: HoldTarget]?
    }
    struct Anchor: Decodable {
        let joint: String?
        let offset: [Float]?
        let along, back: [Float]?  // a hand's place on a bar or a ring (Rings.swift)
    }
    /// Equipment: the props as a USDZ (path relative to the metadata) and as the pipeline describes them.
    struct Setup: Decodable {
        struct Files: Decodable { let usdz: String }
        struct Prop: Decodable {
            let id, kind: String
            let at: [Float]
            let size: [Float]?  // a box
            let axis: String?  // a cylinder
            let radius, length: Float?
            let strap, tube: Float?  // a ring, hanging from `at`
            let anchor: String?  // a band, from `at` to this anchor's point
            let longest: Float?
            let finish: String?  // what it is made of: a key of `finishes`

            /// Half the extent along x, y and z.
            var half: SIMD3<Float> {
                if let size { return SIMD3<Float>(size) / 2 }
                var h = SIMD3<Float>(repeating: radius ?? 0)
                h[["x": 0, "y": 1, "z": 2][axis ?? "x"] ?? 0] = (length ?? 0) / 2
                return h
            }
            /// The corners of the box round it; a ring's as it hangs, its strap `Ring.strapWidth` wide; a band's at `at`.
            var bounds: (low: SIMD3<Float>, high: SIMD3<Float>) {
                let at = SIMD3<Float>(self.at)
                if kind == "band" { return (at, at) }
                guard kind == "ring", let strap, let radius, let tube else { return (at - half, at + half) }
                let x = max(tube, Ring.strapThickness / 2), z = max(radius + tube, Ring.strapWidth / 2)
                return (at + [-x, -(strap + 2 * radius + tube), -z], at + [x, 0, z])
            }
        }
        let files: Files
        let props: [Prop]
    }
    let files: Files
    let palette: Palette
    let layers: [Layer]
    let structures: [Structure]
    let patches: [Patch]?
    let variants: Variants?
    let joints: [Joint]
    let clips: [Clip]
    let poses: [String: Pose]
    let setups: [String: Setup]
    let finishes: [String: Finish]
    let anchors: [String: Anchor]

    func clip(named name: String) -> Clip? { clips.first { $0.name == name } }
    func layer(ofCell cell: Int) -> Layer? {
        layers.first { layer in ([layer.cells] + (layer.moreCells ?? [])).contains { $0[0] <= cell && cell <= $0[1] } }
    }
    /// The default colour of a cell: its structure's own, else its layer's.
    func color(ofCell cell: Int) -> [Int]? {
        structures.first { $0.cell == cell }?.defaultColor ?? layer(ofCell: cell)?.defaultColor
    }
    func cell(ofStructure id: String) -> Int? { structures.first { $0.id == id }?.cell }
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
        let setup: String?  // the equipment the shot shows
        let roles: [String: [String: Double]]?  // structure ids with their intensity, by role (normal view)
    }
    /// A role's colour at intensity 0 and at 1.
    struct Ramp: Decodable { let light, full: [Int] }
    let size: [Int]
    let highlightColor: [Int]
    let roleColors: [String: Ramp]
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
