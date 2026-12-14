import QtQuick
import QtQuick3D

Item {
    id: sceneRoot
    width: 640
    height: 480

    // Orbit camera state
    property real cameraYaw: 16
    property real cameraPitch: 12
    property real cameraDistance: 315
    property real cameraTargetY: 96
    property bool smoothCamera: true

    // Idle breathing / stance animation state
    property bool idleEnabled: true
    property real idlePhase: 0.0

    // Optional external character mesh (.glb / .gltf / .mesh) hook
    property string customMeshSource: ""
    property bool useCustomMesh: false
    property var _runtimeLoaderObj: null

    // Map of the 13 named rig nodes populated on completion
    property var jointNodeMap: ({})

    Component.onCompleted: {
        jointNodeMap = {
            "Hips": hipsNode,
            "Spine": spineNode,
            "Chest": chestNode,
            "Neck": neckNode,
            "Head": headNode,
            "LeftUpperArm": leftUpperArmNode,
            "LeftLowerArm": leftLowerArmNode,
            "RightUpperArm": rightUpperArmNode,
            "RightLowerArm": rightLowerArmNode,
            "LeftThigh": leftThighNode,
            "LeftShin": leftShinNode,
            "RightThigh": rightThighNode,
            "RightShin": rightShinNode
        }
    }

    Behavior on cameraYaw {
        enabled: sceneRoot.smoothCamera
        NumberAnimation { duration: 240; easing.type: Easing.OutCubic }
    }
    Behavior on cameraPitch {
        enabled: sceneRoot.smoothCamera
        NumberAnimation { duration: 240; easing.type: Easing.OutCubic }
    }
    Behavior on cameraDistance {
        enabled: sceneRoot.smoothCamera
        NumberAnimation { duration: 240; easing.type: Easing.OutCubic }
    }

    function setCameraPreset(presetName) {
        smoothCamera = true
        if (presetName === "front") {
            cameraYaw = 0
            cameraPitch = 10
            cameraDistance = 315
            cameraTargetY = 96
        } else if (presetName === "side") {
            cameraYaw = 84
            cameraPitch = 12
            cameraDistance = 325
            cameraTargetY = 96
        } else if (presetName === "three_quarter") {
            cameraYaw = 34
            cameraPitch = 16
            cameraDistance = 320
            cameraTargetY = 96
        } else {
            // "reset"
            cameraYaw = 16
            cameraPitch = 12
            cameraDistance = 315
            cameraTargetY = 96
        }
    }

    function setIdleEnabled(enabled) {
        idleEnabled = !!enabled
        if (!idleEnabled) {
            idlePhase = 0.0
        }
    }

    function setCustomMeshSource(sourceUrl) {
        if (_runtimeLoaderObj) {
            _runtimeLoaderObj.destroy()
            _runtimeLoaderObj = null
        }

        if (!sourceUrl || sourceUrl.length === 0) {
            customMeshSource = ""
            useCustomMesh = false
            customDotMesh.source = ""
            return
        }

        var lower = String(sourceUrl).toLowerCase()
        if (lower.indexOf(".mesh", lower.length - 5) !== -1) {
            customDotMesh.source = sourceUrl
            customMeshSource = sourceUrl
            useCustomMesh = true
            return
        }

        if (lower.indexOf(".glb", lower.length - 4) !== -1 || lower.indexOf(".gltf", lower.length - 5) !== -1) {
            customDotMesh.source = ""
            var qmlSnippet =
                'import QtQuick3D; import QtQuick3D.AssetUtils; ' +
                'RuntimeLoader { source: "' + String(sourceUrl).replace(/\\/g, "\\\\").replace(/"/g, '\\"') + '"; scale: Qt.vector3d(100, 100, 100) }'
            try {
                _runtimeLoaderObj = Qt.createQmlObject(qmlSnippet, customMeshAnchor, "CustomGlbLoader")
                customMeshSource = sourceUrl
                useCustomMesh = (_runtimeLoaderObj !== null)
            } catch (e) {
                _runtimeLoaderObj = null
                customMeshSource = ""
                useCustomMesh = false
            }
            return
        }

        customDotMesh.source = ""
        customMeshSource = ""
        useCustomMesh = false
    }

    function resetPose() {
        var identity = Qt.quaternion(1, 0, 0, 0)
        hipsNode.position = Qt.vector3d(0, 92, 0)
        for (var name in jointNodeMap) {
            if (jointNodeMap[name]) {
                jointNodeMap[name].rotation = identity
            }
        }
    }

    function setJointRotation(jointName, w, x, y, z) {
        var node = jointNodeMap[jointName]
        if (node) {
            node.rotation = Qt.quaternion(w, x, y, z)
        }
    }

    function applyPose(rootX, rootY, rootZ, rotationsObj) {
        hipsNode.position = Qt.vector3d(rootX, rootY, rootZ)
        if (!rotationsObj) {
            return
        }
        for (var name in rotationsObj) {
            var node = jointNodeMap[name]
            var q = rotationsObj[name]
            if (node && q && q.length === 4) {
                node.rotation = Qt.quaternion(q[0], q[1], q[2], q[3])
            }
        }
    }

    Timer {
        id: idleTimer
        interval: 33
        repeat: true
        running: sceneRoot.idleEnabled
        onTriggered: {
            sceneRoot.idlePhase += 0.055
            var p = sceneRoot.idlePhase
            var sway = Math.sin(p)
            var breath = Math.sin(p * 1.8)

            hipsNode.position = Qt.vector3d(sway * 1.6, 92 + breath * 0.7, 0)
            hipsNode.rotation = Quaternion.fromEulerAngles(0, sway * 2.2, sway * 1.1)
            spineNode.rotation = Quaternion.fromEulerAngles(breath * 1.2, 0, -sway * 0.8)
            chestNode.rotation = Quaternion.fromEulerAngles(breath * 1.6, -sway * 1.8, 0)
            neckNode.rotation = Quaternion.fromEulerAngles(-breath * 1.0, sway * 1.2, 0)
            headNode.rotation = Quaternion.fromEulerAngles(breath * 1.1, sway * 2.5, 0)

            leftUpperArmNode.rotation = Quaternion.fromEulerAngles(3 + breath * 1.2, 0, -8 - breath * 1.1)
            leftLowerArmNode.rotation = Quaternion.fromEulerAngles(-14 + breath * 1.5, 0, 0)
            rightUpperArmNode.rotation = Quaternion.fromEulerAngles(3 + breath * 1.2, 0, 8 + breath * 1.1)
            rightLowerArmNode.rotation = Quaternion.fromEulerAngles(-14 + breath * 1.5, 0, 0)

            leftThighNode.rotation = Quaternion.fromEulerAngles(-2, 0, -3 - sway * 0.8)
            leftShinNode.rotation = Quaternion.fromEulerAngles(4, 0, 0)
            rightThighNode.rotation = Quaternion.fromEulerAngles(-2, 0, 3 - sway * 0.8)
            rightShinNode.rotation = Quaternion.fromEulerAngles(4, 0, 0)
        }
    }

    View3D {
        id: view3D
        anchors.fill: parent

        environment: SceneEnvironment {
            clearColor: "#0F1117"
            backgroundMode: SceneEnvironment.Color
            antialiasingMode: SceneEnvironment.MSAA
            antialiasingQuality: SceneEnvironment.High
        }

        // Key warm studio light
        DirectionalLight {
            eulerRotation: Qt.vector3d(-34, -28, 0)
            color: "#FFF4E6"
            brightness: 1.35
            castsShadow: false
        }

        // Cool violet fill light
        DirectionalLight {
            eulerRotation: Qt.vector3d(-20, 125, 0)
            color: "#A794FF"
            brightness: 0.72
        }

        // Subtle Moroccan crimson rim light
        DirectionalLight {
            eulerRotation: Qt.vector3d(15, 165, 0)
            color: "#C84B61"
            brightness: 0.58
        }

        // Orbit Camera Rig
        Node {
            id: cameraPivot
            position: Qt.vector3d(0, sceneRoot.cameraTargetY, 0)
            eulerRotation: Qt.vector3d(-sceneRoot.cameraPitch, sceneRoot.cameraYaw, 0)

            PerspectiveCamera {
                id: mainCamera
                position: Qt.vector3d(0, 0, sceneRoot.cameraDistance)
                clipNear: 10
                clipFar: 2000
                fieldOfView: 40
            }
        }

        // ===== Studio Ground Reference Stage =====
        Node {
            id: studioFloor

            // Main dark circular stage floor
            Model {
                source: "#Cylinder"
                position: Qt.vector3d(0, -1.5, 0)
                scale: Qt.vector3d(2.35, 0.03, 2.35)
                materials: PrincipledMaterial {
                    baseColor: "#161A24"
                    roughness: 0.78
                    metalness: 0.12
                }
            }

            // Inner accent ring
            Model {
                source: "#Cylinder"
                position: Qt.vector3d(0, -2.0, 0)
                scale: Qt.vector3d(2.43, 0.022, 2.43)
                materials: PrincipledMaterial {
                    baseColor: "#7C5CFF"
                    roughness: 0.45
                    emissiveFactor: Qt.vector3d(0.18, 0.12, 0.40)
                }
            }

            // Outer crimson ring accent
            Model {
                source: "#Cylinder"
                position: Qt.vector3d(0, -2.6, 0)
                scale: Qt.vector3d(2.55, 0.014, 2.55)
                materials: PrincipledMaterial {
                    baseColor: "#9B1C31"
                    roughness: 0.5
                    emissiveFactor: Qt.vector3d(0.18, 0.03, 0.06)
                }
            }

            // Crosshair floor markers for depth & orientation
            Model {
                source: "#Cube"
                position: Qt.vector3d(0, 0.2, 0)
                scale: Qt.vector3d(1.7, 0.008, 0.022)
                materials: PrincipledMaterial {
                    baseColor: "#252B3B"
                    roughness: 0.9
                }
            }
            Model {
                source: "#Cube"
                position: Qt.vector3d(0, 0.2, 0)
                scale: Qt.vector3d(0.022, 0.008, 1.7)
                materials: PrincipledMaterial {
                    baseColor: "#252B3B"
                    roughness: 0.9
                }
            }
            // Forward (+Z) stage cue
            Model {
                source: "#Cube"
                position: Qt.vector3d(0, 0.4, 96)
                scale: Qt.vector3d(0.16, 0.01, 0.04)
                materials: PrincipledMaterial {
                    baseColor: "#D4AF37"
                    roughness: 0.4
                    metalness: 0.5
                }
            }
        }

        // ===== Shared Moroccan Attire Materials =====
        PrincipledMaterial {
            id: creamTunicMat
            baseColor: "#EAE0CC"
            roughness: 0.68
            metalness: 0.04
        }
        PrincipledMaterial {
            id: crimsonSashMat
            baseColor: "#8B1E3F"
            roughness: 0.52
            metalness: 0.1
        }
        PrincipledMaterial {
            id: goldTrimMat
            baseColor: "#D4AF37"
            roughness: 0.34
            metalness: 0.65
        }
        PrincipledMaterial {
            id: darkTrousersMat
            baseColor: "#1D2332"
            roughness: 0.72
            metalness: 0.06
        }
        PrincipledMaterial {
            id: skinMat
            baseColor: "#C8966E"
            roughness: 0.58
            metalness: 0.02
        }
        PrincipledMaterial {
            id: fezMat
            baseColor: "#9B1C31"
            roughness: 0.50
            metalness: 0.05
        }
        PrincipledMaterial {
            id: baboucheMat
            baseColor: "#C89B3C"
            roughness: 0.52
            metalness: 0.12
        }
        PrincipledMaterial {
            id: jointAccentMat
            baseColor: "#2D3346"
            roughness: 0.5
            metalness: 0.25
        }

        // ===== Hierarchical 13-Joint Moroccan Dancer Rig =====
        Node {
            id: hipsNode
            objectName: "Hips"
            position: Qt.vector3d(0, 92, 0)

            // Optional custom .glb / .gltf / .mesh character visual root attached to Hips
            Node {
                id: customMeshAnchor
                visible: sceneRoot.useCustomMesh

                Model {
                    id: customDotMesh
                    visible: sceneRoot.useCustomMesh && source.toString().length > 0
                    materials: [creamTunicMat]
                }
            }

            // Pelvis core + tunic skirt hem (built-in rig visuals)
            Node {
                visible: !sceneRoot.useCustomMesh
                Model {
                    source: "#Sphere"
                    position: Qt.vector3d(0, 1, 0)
                    scale: Qt.vector3d(0.28, 0.16, 0.21)
                    materials: [creamTunicMat]
                }
                Model {
                    source: "#Cylinder"
                    position: Qt.vector3d(0, -4.5, 0)
                    scale: Qt.vector3d(0.285, 0.11, 0.21)
                    materials: [creamTunicMat]
                }
            }

            Node {
                id: spineNode
                objectName: "Spine"
                position: Qt.vector3d(0, 10, 0)

                Node {
                    visible: !sceneRoot.useCustomMesh
                    // Crimson Moroccan waist sash + gold buckle detail
                    Model {
                        source: "#Cylinder"
                        position: Qt.vector3d(0, 1, 0)
                        scale: Qt.vector3d(0.29, 0.095, 0.215)
                        materials: [crimsonSashMat]
                    }
                    Model {
                        source: "#Cube"
                        position: Qt.vector3d(0, 1, 10.6)
                        scale: Qt.vector3d(0.072, 0.068, 0.018)
                        materials: [goldTrimMat]
                    }
                    // Lower torso tapered cream tunic
                    Model {
                        source: "#Cylinder"
                        position: Qt.vector3d(0, 12, 0)
                        scale: Qt.vector3d(0.265, 0.22, 0.19)
                        materials: [creamTunicMat]
                    }
                }

                Node {
                    id: chestNode
                    objectName: "Chest"
                    position: Qt.vector3d(0, 22, 0)

                    Node {
                        visible: !sceneRoot.useCustomMesh
                        // Upper chest & smooth collar silhouette
                        Model {
                            source: "#Cylinder"
                            position: Qt.vector3d(0, 12.5, 0)
                            scale: Qt.vector3d(0.31, 0.25, 0.205)
                            materials: [creamTunicMat]
                        }
                        Model {
                            source: "#Sphere"
                            position: Qt.vector3d(0, 22, 0)
                            scale: Qt.vector3d(0.33, 0.11, 0.205)
                            materials: [creamTunicMat]
                        }
                        // Rounded deltoid shoulder caps
                        Model {
                            source: "#Sphere"
                            position: Qt.vector3d(17.5, 21.5, 0)
                            scale: Qt.vector3d(0.115, 0.105, 0.115)
                            materials: [creamTunicMat]
                        }
                        Model {
                            source: "#Sphere"
                            position: Qt.vector3d(-17.5, 21.5, 0)
                            scale: Qt.vector3d(0.115, 0.105, 0.115)
                            materials: [creamTunicMat]
                        }
                        // Burgundy Moroccan chest embroidery placket (+Z facing forward)
                        Model {
                            source: "#Cube"
                            position: Qt.vector3d(0, 13, 9.8)
                            scale: Qt.vector3d(0.068, 0.22, 0.020)
                            materials: [crimsonSashMat]
                        }
                        Model {
                            source: "#Cube"
                            position: Qt.vector3d(0, 13, 10.3)
                            scale: Qt.vector3d(0.022, 0.20, 0.014)
                            materials: [goldTrimMat]
                        }
                    }

                    Node {
                        id: neckNode
                        objectName: "Neck"
                        position: Qt.vector3d(0, 27, 0)

                        Model {
                            visible: !sceneRoot.useCustomMesh
                            source: "#Cylinder"
                            position: Qt.vector3d(0, 4.5, 0)
                            scale: Qt.vector3d(0.095, 0.105, 0.095)
                            materials: [skinMat]
                        }

                        Node {
                            id: headNode
                            objectName: "Head"
                            position: Qt.vector3d(0, 9, 0)

                            Node {
                                visible: !sceneRoot.useCustomMesh
                                // Head sphere
                                Model {
                                    source: "#Sphere"
                                    position: Qt.vector3d(0, 10.0, 0)
                                    scale: Qt.vector3d(0.18, 0.215, 0.19)
                                    materials: [skinMat]
                                }
                                // Subtle nose cue on +Z so facing is unmistakable
                                Model {
                                    source: "#Cube"
                                    position: Qt.vector3d(0, 9.2, 9.2)
                                    scale: Qt.vector3d(0.028, 0.042, 0.028)
                                    materials: [skinMat]
                                }
                                // Traditional Moroccan Fez / Tarbouche + gold band
                                Model {
                                    source: "#Cylinder"
                                    position: Qt.vector3d(0, 20.5, -0.4)
                                    scale: Qt.vector3d(0.165, 0.125, 0.165)
                                    materials: [fezMat]
                                }
                                Model {
                                    source: "#Cylinder"
                                    position: Qt.vector3d(0, 15.8, -0.4)
                                    scale: Qt.vector3d(0.172, 0.015, 0.172)
                                    materials: [goldTrimMat]
                                }
                                Model {
                                    source: "#Cylinder"
                                    position: Qt.vector3d(4.2, 20.0, -4.2)
                                    eulerRotation: Qt.vector3d(12, 0, -18)
                                    scale: Qt.vector3d(0.016, 0.08, 0.016)
                                    materials: [darkTrousersMat]
                                }
                            }
                        }
                    }

                    // Left Arm (+X side)
                    Node {
                        id: leftUpperArmNode
                        objectName: "LeftUpperArm"
                        position: Qt.vector3d(19.5, 21.5, 0)

                        Node {
                            visible: !sceneRoot.useCustomMesh
                            Model {
                                source: "#Sphere"
                                scale: Qt.vector3d(0.095, 0.095, 0.095)
                                materials: [creamTunicMat]
                            }
                            Model {
                                source: "#Cylinder"
                                position: Qt.vector3d(0, -13.5, 0)
                                scale: Qt.vector3d(0.092, 0.27, 0.092)
                                materials: [creamTunicMat]
                            }
                            // Sleeve cuff band
                            Model {
                                source: "#Cylinder"
                                position: Qt.vector3d(0, -24.5, 0)
                                scale: Qt.vector3d(0.098, 0.028, 0.098)
                                materials: [crimsonSashMat]
                            }
                        }

                        Node {
                            id: leftLowerArmNode
                            objectName: "LeftLowerArm"
                            position: Qt.vector3d(0, -27.5, 0)

                            Node {
                                visible: !sceneRoot.useCustomMesh
                                Model {
                                    source: "#Sphere"
                                    scale: Qt.vector3d(0.078, 0.078, 0.078)
                                    materials: [jointAccentMat]
                                }
                                Model {
                                    source: "#Cylinder"
                                    position: Qt.vector3d(0, -12.0, 0)
                                    scale: Qt.vector3d(0.074, 0.24, 0.074)
                                    materials: [skinMat]
                                }
                                Model {
                                    source: "#Sphere"
                                    position: Qt.vector3d(0, -25.0, 0)
                                    scale: Qt.vector3d(0.082, 0.09, 0.068)
                                    materials: [skinMat]
                                }
                            }
                        }
                    }

                    // Right Arm (-X side)
                    Node {
                        id: rightUpperArmNode
                        objectName: "RightUpperArm"
                        position: Qt.vector3d(-19.5, 21.5, 0)

                        Node {
                            visible: !sceneRoot.useCustomMesh
                            Model {
                                source: "#Sphere"
                                scale: Qt.vector3d(0.095, 0.095, 0.095)
                                materials: [creamTunicMat]
                            }
                            Model {
                                source: "#Cylinder"
                                position: Qt.vector3d(0, -13.5, 0)
                                scale: Qt.vector3d(0.092, 0.27, 0.092)
                                materials: [creamTunicMat]
                            }
                            Model {
                                source: "#Cylinder"
                                position: Qt.vector3d(0, -24.5, 0)
                                scale: Qt.vector3d(0.098, 0.028, 0.098)
                                materials: [crimsonSashMat]
                            }
                        }

                        Node {
                            id: rightLowerArmNode
                            objectName: "RightLowerArm"
                            position: Qt.vector3d(0, -27.5, 0)

                            Node {
                                visible: !sceneRoot.useCustomMesh
                                Model {
                                    source: "#Sphere"
                                    scale: Qt.vector3d(0.078, 0.078, 0.078)
                                    materials: [jointAccentMat]
                                }
                                Model {
                                    source: "#Cylinder"
                                    position: Qt.vector3d(0, -12.0, 0)
                                    scale: Qt.vector3d(0.074, 0.24, 0.074)
                                    materials: [skinMat]
                                }
                                Model {
                                    source: "#Sphere"
                                    position: Qt.vector3d(0, -25.0, 0)
                                    scale: Qt.vector3d(0.082, 0.09, 0.068)
                                    materials: [skinMat]
                                }
                            }
                        }
                    }
                }
            }

            // Left Leg (+X side)
            Node {
                id: leftThighNode
                objectName: "LeftThigh"
                position: Qt.vector3d(9.5, -4, 0)

                Node {
                    visible: !sceneRoot.useCustomMesh
                    Model {
                        source: "#Sphere"
                        scale: Qt.vector3d(0.12, 0.12, 0.12)
                        materials: [darkTrousersMat]
                    }
                    Model {
                        source: "#Cylinder"
                        position: Qt.vector3d(0, -20.5, 0)
                        scale: Qt.vector3d(0.125, 0.41, 0.125)
                        materials: [darkTrousersMat]
                    }
                }

                Node {
                    id: leftShinNode
                    objectName: "LeftShin"
                    position: Qt.vector3d(0, -41, 0)

                    Node {
                        visible: !sceneRoot.useCustomMesh
                        Model {
                            source: "#Sphere"
                            scale: Qt.vector3d(0.098, 0.098, 0.098)
                            materials: [jointAccentMat]
                        }
                        Model {
                            source: "#Cylinder"
                            position: Qt.vector3d(0, -20, 0)
                            scale: Qt.vector3d(0.095, 0.40, 0.095)
                            materials: [darkTrousersMat]
                        }
                        // Moroccan Babouche slipper pointing +Z
                        Model {
                            source: "#Sphere"
                            position: Qt.vector3d(0, -41.5, 4.5)
                            scale: Qt.vector3d(0.095, 0.065, 0.20)
                            materials: [baboucheMat]
                        }
                    }
                }
            }

            // Right Leg (-X side)
            Node {
                id: rightThighNode
                objectName: "RightThigh"
                position: Qt.vector3d(-9.5, -4, 0)

                Node {
                    visible: !sceneRoot.useCustomMesh
                    Model {
                        source: "#Sphere"
                        scale: Qt.vector3d(0.12, 0.12, 0.12)
                        materials: [darkTrousersMat]
                    }
                    Model {
                        source: "#Cylinder"
                        position: Qt.vector3d(0, -20.5, 0)
                        scale: Qt.vector3d(0.125, 0.41, 0.125)
                        materials: [darkTrousersMat]
                    }
                }

                Node {
                    id: rightShinNode
                    objectName: "RightShin"
                    position: Qt.vector3d(0, -41, 0)

                    Node {
                        visible: !sceneRoot.useCustomMesh
                        Model {
                            source: "#Sphere"
                            scale: Qt.vector3d(0.098, 0.098, 0.098)
                            materials: [jointAccentMat]
                        }
                        Model {
                            source: "#Cylinder"
                            position: Qt.vector3d(0, -20, 0)
                            scale: Qt.vector3d(0.095, 0.40, 0.095)
                            materials: [darkTrousersMat]
                        }
                        Model {
                            source: "#Sphere"
                            position: Qt.vector3d(0, -41.5, 4.5)
                            scale: Qt.vector3d(0.095, 0.065, 0.20)
                            materials: [baboucheMat]
                        }
                    }
                }
            }
        }
    }

    // Mouse Orbit & Wheel Zoom Overlay
    MouseArea {
        id: orbitArea
        anchors.fill: parent
        acceptedButtons: Qt.LeftButton | Qt.RightButton

        property real lastX: 0
        property real lastY: 0
        property bool dragging: false

        onPressed: function(mouse) {
            lastX = mouse.x
            lastY = mouse.y
            dragging = true
            sceneRoot.smoothCamera = false
        }
        onReleased: {
            dragging = false
            sceneRoot.smoothCamera = true
        }
        onPositionChanged: function(mouse) {
            if (!dragging) {
                return
            }
            var dx = mouse.x - lastX
            var dy = mouse.y - lastY
            lastX = mouse.x
            lastY = mouse.y

            sceneRoot.cameraYaw = (sceneRoot.cameraYaw - dx * 0.45) % 360
            var nextPitch = sceneRoot.cameraPitch + dy * 0.35
            sceneRoot.cameraPitch = Math.max(-35, Math.min(60, nextPitch))
        }
        onWheel: function(wheel) {
            sceneRoot.smoothCamera = false
            var delta = wheel.angleDelta.y / 120.0
            var nextDist = sceneRoot.cameraDistance - delta * 22.0
            sceneRoot.cameraDistance = Math.max(170, Math.min(520, nextDist))
            sceneRoot.smoothCamera = true
        }
        onDoubleClicked: {
            sceneRoot.setCameraPreset("reset")
        }
    }
}
