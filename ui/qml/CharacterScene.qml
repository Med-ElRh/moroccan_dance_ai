import QtQuick
import QtQuick3D
import "dancer"

Item {
    id: sceneRoot
    width: 640
    height: 480

    // Orbit camera state (centimeter studio space matching Dancer.qml ~177.4 cm height)
    property real cameraYaw: 32
    property real cameraPitch: 13
    property real cameraDistance: 340
    property real cameraTargetY: 92
    property bool smoothCamera: true

    // Idle breathing / relaxed A-pose stance animation state
    property bool idleEnabled: true
    property real idlePhase: 0.0

    // Optional external character mesh (.glb / .gltf / .mesh) hook
    property string customMeshSource: ""
    property bool useCustomMesh: false
    property var _runtimeLoaderObj: null

    // Expose driven joint map matching Dancer.qml's 20 exposed Mixamo joints
    property var jointNodeMap: ({})

    // Exact bind-pose local quaternions [w, x, y, z] from Dancer.qml for bind-relative idle stance
    readonly property var _bindQuats: ({
        "hips": [1.0, 0.0, 0.0, 0.0],
        "spine": [0.999249, -0.0387489, 0.0, 0.0],
        "spine1": [1.0, 0.0, 0.0, 0.0],
        "spine2": [1.0, 0.0, 0.0, 0.0],
        "neck": [0.999249, 0.0387489, 0.0, 0.0],
        "head": [1.0, 0.0, 0.0, 0.0],
        "leftShoulder": [-0.432662, -0.551001, -0.44073, 0.561212],
        "leftArm": [0.994901, -0.0993063, 0.00174989, -0.0175312],
        "leftForeArm": [0.997946, -0.0328729, -0.00181048, 0.0549619],
        "leftHand": [0.99467, 0.0521618, 0.0888837, -0.00329875],
        "rightShoulder": [0.432448, 0.550681, -0.440986, 0.56149],
        "rightArm": [0.994942, -0.0991876, -0.00157375, 0.0157862],
        "rightForeArm": [0.998152, -0.0331443, 0.00169001, -0.0508953],
        "rightHand": [0.99496, 0.0527862, -0.085154, -0.00421839],
        "leftUpLeg": [-0.0412233, -0.00142799, -0.03459, 0.99855],
        "leftLeg": [0.99991, 0.0130084, -4.26795e-05, -0.00328063],
        "leftFoot": [0.862776, 0.505562, -0.0043146, 0.00252823],
        "rightUpLeg": [0.0412244, 0.00142149, -0.0344318, 0.998555],
        "rightLeg": [0.999856, 0.0166382, 5.42811e-05, 0.00326197],
        "rightFoot": [0.870469, 0.492196, 0.00445911, -0.00252135]
    })

    Component.onCompleted: {
        jointNodeMap = dancer.joints
        _applyRelaxedIdlePose(0.0)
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
    Behavior on cameraTargetY {
        enabled: sceneRoot.smoothCamera
        NumberAnimation { duration: 240; easing.type: Easing.OutCubic }
    }

    function _mulQ(a, b) {
        return [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
        ]
    }

    function _axisAngleQ(ax, ay, az, deg) {
        var half = (deg * Math.PI / 180.0) * 0.5
        var s = Math.sin(half)
        return [Math.cos(half), ax * s, ay * s, az * s]
    }

    function _setBindRelative(jointKey, deltaQ) {
        var node = dancer.joints[jointKey]
        var baseQ = _bindQuats[jointKey]
        if (!node || !baseQ) {
            return
        }
        var outQ = deltaQ ? _mulQ(baseQ, deltaQ) : baseQ
        node.rotation = Qt.quaternion(outQ[0], outQ[1], outQ[2], outQ[3])
    }

    function _applyRelaxedIdlePose(p) {
        var sway = Math.sin(p)
        var breath = Math.sin(p * 1.8)

        var hipsPos = Qt.vector3d(sway * 1.15, 94.64 + breath * 0.14, 1.11975)
        dancer.joints["hips"].position = hipsPos
        customMeshAnchor.position = hipsPos

        _setBindRelative("hips", _mulQ(_axisAngleQ(0, 1, 0, sway * 1.8), _axisAngleQ(0, 0, 1, sway * 0.8)))
        _setBindRelative("spine", _mulQ(_axisAngleQ(1, 0, 0, breath * 0.7), _axisAngleQ(0, 0, 1, -sway * 0.5)))
        _setBindRelative("spine1", _axisAngleQ(1, 0, 0, breath * 0.7))
        _setBindRelative("spine2", _mulQ(_axisAngleQ(1, 0, 0, breath * 0.9), _axisAngleQ(0, 1, 0, -sway * 1.1)))
        _setBindRelative("neck", _mulQ(_axisAngleQ(1, 0, 0, -breath * 0.7), _axisAngleQ(0, 1, 0, sway * 0.8)))
        _setBindRelative("head", _mulQ(_axisAngleQ(1, 0, 0, -breath * 0.6), _axisAngleQ(0, 1, 0, sway * 1.4)))

        // Natural relaxed A-pose shoulders & arms (not rigid T-pose)
        _setBindRelative("leftShoulder", _axisAngleQ(1, 0, 0, 6.0 - breath * 0.6))
        _setBindRelative(
            "leftArm",
            _mulQ(_axisAngleQ(1, 0, 0, 64.0 - breath * 0.8), _axisAngleQ(0, 0, 1, 4.0))
        )
        _setBindRelative("leftForeArm", _axisAngleQ(0, 0, 1, 14.0 + breath * 1.0))
        _setBindRelative("leftHand", null)

        _setBindRelative("rightShoulder", _axisAngleQ(1, 0, 0, 6.0 - breath * 0.6))
        _setBindRelative(
            "rightArm",
            _mulQ(_axisAngleQ(1, 0, 0, 64.0 - breath * 0.8), _axisAngleQ(0, 0, 1, -4.0))
        )
        _setBindRelative("rightForeArm", _axisAngleQ(0, 0, 1, -14.0 - breath * 1.0))
        _setBindRelative("rightHand", null)

        // Softened knees (+3 thigh, -6 shin, +3 ankle -> net 0 sole pitch, boots flat on y = 0)
        _setBindRelative(
            "leftUpLeg",
            _mulQ(_axisAngleQ(1, 0, 0, 3.0), _axisAngleQ(0, 0, 1, -sway * 0.6))
        )
        _setBindRelative("leftLeg", _axisAngleQ(1, 0, 0, -6.0))
        _setBindRelative("leftFoot", _axisAngleQ(1, 0, 0, 3.0))

        _setBindRelative(
            "rightUpLeg",
            _mulQ(_axisAngleQ(1, 0, 0, 3.0), _axisAngleQ(0, 0, 1, -sway * 0.6))
        )
        _setBindRelative("rightLeg", _axisAngleQ(1, 0, 0, -6.0))
        _setBindRelative("rightFoot", _axisAngleQ(1, 0, 0, 3.0))
    }

    function setCameraPreset(presetName) {
        smoothCamera = true
        if (presetName === "front") {
            cameraYaw = 0
            cameraPitch = 8
            cameraDistance = 335
            cameraTargetY = 92
        } else if (presetName === "side") {
            cameraYaw = 86
            cameraPitch = 10
            cameraDistance = 345
            cameraTargetY = 92
        } else if (presetName === "three_quarter") {
            cameraYaw = 32
            cameraPitch = 13
            cameraDistance = 340
            cameraTargetY = 92
        } else {
            // "reset"
            cameraYaw = 16
            cameraPitch = 11
            cameraDistance = 335
            cameraTargetY = 92
        }
    }

    function setIdleEnabled(enabled) {
        idleEnabled = !!enabled
        if (idleEnabled) {
            _applyRelaxedIdlePose(idlePhase)
        } else {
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
        idlePhase = 0.0
        _applyRelaxedIdlePose(0.0)
    }

    function setJointRotation(jointName, w, x, y, z) {
        var node = dancer.joints[jointName]
        if (node) {
            node.rotation = Qt.quaternion(w, x, y, z)
        }
    }

    function _isFiniteNum(v) {
        return typeof v === "number" && isFinite(v)
    }

    function _applyPoseObject(data) {
        if (!data || typeof data !== "object") {
            return false
        }
        var joints = dancer.joints
        if (!joints) {
            return false
        }

        var p = data.hipsPosition || data.hips_position || data.rootPosition || data.position
        if (p && p.length === 3 && _isFiniteNum(p[0]) && _isFiniteNum(p[1]) && _isFiniteNum(p[2])) {
            var hipsVec = Qt.vector3d(p[0], p[1], p[2])
            if (joints.hips) {
                joints.hips.position = hipsVec
            }
            customMeshAnchor.position = hipsVec
        }

        var rots = data.rotations || data
        var appliedCount = 0
        for (var key in joints) {
            var joint = joints[key]
            var q = rots[key]
            if (
                joint && q && q.length === 4 &&
                _isFiniteNum(q[0]) && _isFiniteNum(q[1]) &&
                _isFiniteNum(q[2]) && _isFiniteNum(q[3])
            ) {
                var normSq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
                if (normSq > 1e-8) {
                    var invNorm = 1.0 / Math.sqrt(normSq)
                    joint.rotation = Qt.quaternion(
                        q[0] * invNorm,
                        q[1] * invNorm,
                        q[2] * invNorm,
                        q[3] * invNorm
                    )
                    appliedCount += 1
                }
            }
        }
        return appliedCount > 0
    }

    function applyPoseJson(poseJson) {
        if (!poseJson || typeof poseJson !== "string") {
            return false
        }
        try {
            return _applyPoseObject(JSON.parse(poseJson))
        } catch (e) {
            return false
        }
    }

    function applyPose(poseDict) {
        if (typeof poseDict === "string") {
            return applyPoseJson(poseDict)
        }
        return _applyPoseObject(poseDict)
    }

    Timer {
        id: idleTimer
        interval: 33
        repeat: true
        running: sceneRoot.idleEnabled
        onTriggered: {
            sceneRoot.idlePhase += 0.055
            sceneRoot._applyRelaxedIdlePose(sceneRoot.idlePhase)
        }
    }

    View3D {
        id: view3D
        anchors.fill: parent

        environment: SceneEnvironment {
            clearColor: "#0F1117"
            backgroundMode: SceneEnvironment.Color
            antialiasingMode: SceneEnvironment.NoAA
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
            castsShadow: false
        }

        // Subtle Moroccan crimson rim light
        DirectionalLight {
            eulerRotation: Qt.vector3d(15, 165, 0)
            color: "#C84B61"
            brightness: 0.58
            castsShadow: false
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

        // ===== Studio Ground Reference Stage (y = 0.0 cm top surface) =====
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

            // Flush crosshair floor markers for depth & orientation
            Model {
                source: "#Cube"
                position: Qt.vector3d(0, 0.02, 0)
                scale: Qt.vector3d(1.7, 0.001, 0.022)
                materials: PrincipledMaterial {
                    baseColor: "#252B3B"
                    roughness: 0.9
                }
            }
            Model {
                source: "#Cube"
                position: Qt.vector3d(0, 0.02, 0)
                scale: Qt.vector3d(0.022, 0.001, 1.7)
                materials: PrincipledMaterial {
                    baseColor: "#252B3B"
                    roughness: 0.9
                }
            }

            // Forward (+Z) stage cue
            Model {
                source: "#Cube"
                position: Qt.vector3d(0, 0.25, 96)
                scale: Qt.vector3d(0.16, 0.006, 0.04)
                materials: PrincipledMaterial {
                    baseColor: "#D4AF37"
                    roughness: 0.4
                    metalness: 0.5
                }
            }
        }

        // ===== Compiled Mixamo Avatar (1:1 cm scale, grounded at y = 0, facing +Z) =====
        Dancer {
            id: dancer
            visible: !sceneRoot.useCustomMesh
            scale: Qt.vector3d(1.0, 1.0, 1.0)
        }

        // Optional custom .glb / .gltf / .mesh character visual root
        Node {
            id: customMeshAnchor
            position: Qt.vector3d(0, 94.751, 1.11975)
            visible: sceneRoot.useCustomMesh

            Model {
                id: customDotMesh
                visible: sceneRoot.useCustomMesh && source.toString().length > 0
                materials: PrincipledMaterial {
                    baseColor: "#EAE0CC"
                    roughness: 0.68
                    metalness: 0.04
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
            sceneRoot.cameraDistance = Math.max(170, Math.min(540, nextDist))
            sceneRoot.smoothCamera = true
        }
        onDoubleClicked: {
            sceneRoot.setCameraPreset("reset")
        }
    }
}
