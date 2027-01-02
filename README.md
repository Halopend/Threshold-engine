# Verified engine

The engine described in [the specification](Context/VERIFIED_ENGINE_SPEC.md). What was measured is in [the findings](Context/VERIFIED_ENGINE_FINDINGS.md). The laws it relies on are proven in Lean, in [`Proofs`](Proofs/README.md): `Scripts/check_proofs.sh`.

It is a Swift package of its own, made for [Threshold](https://github.com/Halopend/MetalRaymarch-main), which has it as a submodule in `Engine/`. It shares no code with the app. The viewer, some tests and the headset app also use the app's scenes and formulas, and find them only from inside a checkout of the app.

```
swift test
swift run -c release engine-viewer          # a window to play in: orbit, sliders, frame time
swift run -c release engine-demo pictures   # stills and timings; `pictures` must exist
swift run -c release engine-demo shapes pictures   # the same for every flat-faced shape
swift run -c release engine-demo polytopes pictures   # and for repeats on other polytopes
swift run -c release engine-demo formulas pictures   # and for every .threshfx distance formula
swift run -c release engine-demo levels pictures     # repeats with a colour for each level
swift run -c release engine-demo scenes pictures     # the app's Kleinian scenes
```

On Vision Pro or in its simulator: open `Sources/engine-viewer/Vision/EngineVision.xcodeproj` and run it.

| File | Holds |
|---|---|
| `Scene.swift` | What is edited: nodes with permanent IDs, placements, formulas, camera, light |
| `Polytope.swift` | Mirror groups, and repeats on their sites with turned and mixed levels |
| `Form.swift` | Shapes that no mirrors make: rounded box, torus, cone, box frame and others, alone or in repeats. Four go on for ever and stay alone |
| `FormulaFile.swift` | Reads `.threshfx` files: controls, helpers, and what is refused |
| `SceneFile.swift` | Reads the shape, its transforms and the view from the app's `.thresh` scenes |
| `Transform.swift` | The space transforms: folds, inversions, mirrors, repeats |
| `TransformStep.swift` | The app's list of transforms, live or from a scene, read as the engine's |
| `Compiler.swift` | Scene → shader source for exactly its nodes, and each node's numbers, merged on the CPU |
| `ShaderLibrary.swift` | Solved repeats and solids, shared camera and shadow rays, the geometry pass, and the separate look pass |
| `EyeView.swift` | Where an eye is and where its pixels look: a flat camera's, or a headset's |
| `Palette.swift` | A scene's own colours, lights and grade |
| `Surface.swift` | What a surface looks like: metal, glass and others from `.threshfx` files, one for a scene |
| `Atmosphere.swift` | Fog, glow and others from `.threshfx` files, any number in a row |
| `Easing.swift` | Values that glide to a new setting |
| `Standing.swift` | How a room stands in a scene, and hands that move it |
| `Glimpses.swift` | Tiny pictures of many settings at once, to compare them: how near the shape is each way |
| `Renderer.swift` | Pipelines by source, buffers, one frame |
| `Formulas/` | The app's built-in fractals as files. Generated: run `Scripts/export_builtin_formulas.py` after changing one |
| `Formulas/Atmospheres/` | Fog and glow, written by hand, and four of the app's own atmospheres |
| `Formulas/Surfaces/` | Cel shading, written by hand |
| `engine-viewer/` | A Mac window for development. Temporary and not shipped, so its text is not translated |
| `engine-viewer/Shared/` | What the Mac and headset viewers both show: frames a second and frame time (`FrameMeter.swift`) |
| `engine-viewer/Vision/` | The same for Vision Pro, and as temporary. The project is made from `project.yml` by `xcodegen` |

**What it does:** the union of solved repeats with cube symmetry (balls, cubes, octahedra, rhombic solids, in 3D or a slice of 4D or 5D), repeats on any regular polytope of 3D or 4D, with a different one, a turn and a shape for every level, also shapes with a distance of their own such as a torus or a box frame, solved convex solids from their faces in any dimension, and custom distance formulas, from `.threshfx` files or from code, with one light, hard shadows, a colour per node or for each level of a repeat, which can pulse, and room kept clear around the viewer. Any shape can go through a list of space transforms. Those made of mirrors and similarities can be solved too, for exact edges (`isExact`); marching them is faster. A finished scene can be locked: its values are compiled in. The whole scene can be cut to a ball, a cube or another regular solid, with a soft edge, and can leave the room behind it visible. It opens the app's `.thresh` scenes with their colours and lights, and says what of the shape it leaves out.

**What it does not do yet:** hollow solids, intersecting and subtracting, the app's other transforms (twist, bend, ripple, Möbius and so on), reusing rays between frames, and music.

Only structure compiles: the kinds of node, their order, dimension and level count. Moving, sizing, colouring and lighting rewrite a few hundred bytes.
