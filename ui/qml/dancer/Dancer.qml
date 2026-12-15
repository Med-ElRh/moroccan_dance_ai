import QtQuick
import QtQuick3D

Node {
    id: root
    objectName: "Root"

    readonly property var joints: ({
        "hips": mixamorig1_Hips,
        "spine": mixamorig1_Spine,
        "spine1": mixamorig1_Spine1,
        "spine2": mixamorig1_Spine2,
        "neck": mixamorig1_Neck,
        "head": mixamorig1_Head,
        "leftShoulder": mixamorig1_LeftShoulder,
        "leftArm": mixamorig1_LeftArm,
        "leftForeArm": mixamorig1_LeftForeArm,
        "leftHand": mixamorig1_LeftHand,
        "rightShoulder": mixamorig1_RightShoulder,
        "rightArm": mixamorig1_RightArm,
        "rightForeArm": mixamorig1_RightForeArm,
        "rightHand": mixamorig1_RightHand,
        "leftUpLeg": mixamorig1_LeftUpLeg,
        "leftLeg": mixamorig1_LeftLeg,
        "leftFoot": mixamorig1_LeftFoot,
        "rightUpLeg": mixamorig1_RightUpLeg,
        "rightLeg": mixamorig1_RightLeg,
        "rightFoot": mixamorig1_RightFoot
    })

    // Resources
    property url textureData: "maps/textureData.png"
    property url textureData73: "maps/textureData73.png"
    property url textureData94: "maps/textureData94.png"
    Texture {
        id: ____________home_app_mixamo_mini_tmp_skins_e805cd95_6d9b_4c97_b530_b57dae5f978b_fbm_Ch17_1001_Diffuse_png_texture
        objectName: "../../../../home/app/mixamo-mini/tmp/skins_e805cd95-6d9b-4c97-b530-b57dae5f978b.fbm/Ch17_1001_Diffuse.png"
        generateMipmaps: true
        mipFilter: Texture.Linear
        source: root.textureData
    }
    Texture {
        id: ____________home_app_mixamo_mini_tmp_skins_e805cd95_6d9b_4c97_b530_b57dae5f978b_fbm_Ch17_1001_Normal_png_texture
        objectName: "../../../../home/app/mixamo-mini/tmp/skins_e805cd95-6d9b-4c97-b530-b57dae5f978b.fbm/Ch17_1001_Normal.png"
        generateMipmaps: true
        mipFilter: Texture.Linear
        source: root.textureData73
    }
    Texture {
        id: ____________home_app_mixamo_mini_tmp_skins_e805cd95_6d9b_4c97_b530_b57dae5f978b_fbm_Ch17_1002_Diffuse_png_texture
        objectName: "../../../../home/app/mixamo-mini/tmp/skins_e805cd95-6d9b-4c97-b530-b57dae5f978b.fbm/Ch17_1002_Diffuse.png"
        generateMipmaps: true
        mipFilter: Texture.Linear
        source: root.textureData94
    }
    PrincipledMaterial {
        id: ch17_body_material
        objectName: "Ch17_body"
        baseColor: "#ffcccccc"
        baseColorMap: ____________home_app_mixamo_mini_tmp_skins_e805cd95_6d9b_4c97_b530_b57dae5f978b_fbm_Ch17_1001_Diffuse_png_texture
        roughness: 0.5527864098548889
        // Disabled normalMap for integrated GPU real-time studio playback
        // normalMap: ____________home_app_mixamo_mini_tmp_skins_e805cd95_6d9b_4c97_b530_b57dae5f978b_fbm_Ch17_1001_Normal_png_texture
    }
    Skin {
        id: skin
        joints: [
            mixamorig1_Spine2,
            mixamorig1_Neck,
            mixamorig1_Head,
            mixamorig1_HeadTop_End,
            mixamorig1_LeftShoulder,
            mixamorig1_LeftArm,
            mixamorig1_LeftForeArm,
            mixamorig1_LeftHand,
            mixamorig1_LeftHandThumb1,
            mixamorig1_LeftHandThumb2,
            mixamorig1_LeftHandThumb3,
            mixamorig1_LeftHandThumb4,
            mixamorig1_LeftHandIndex1,
            mixamorig1_LeftHandIndex2,
            mixamorig1_LeftHandIndex3,
            mixamorig1_LeftHandIndex4,
            mixamorig1_LeftHandMiddle1,
            mixamorig1_LeftHandMiddle2,
            mixamorig1_LeftHandMiddle3,
            mixamorig1_LeftHandMiddle4,
            mixamorig1_LeftHandRing1,
            mixamorig1_LeftHandRing2,
            mixamorig1_LeftHandRing3,
            mixamorig1_LeftHandRing4,
            mixamorig1_LeftHandPinky1,
            mixamorig1_LeftHandPinky2,
            mixamorig1_LeftHandPinky3,
            mixamorig1_LeftHandPinky4,
            mixamorig1_RightShoulder,
            mixamorig1_RightArm,
            mixamorig1_RightForeArm,
            mixamorig1_RightHand,
            mixamorig1_RightHandThumb1,
            mixamorig1_RightHandThumb2,
            mixamorig1_RightHandThumb3,
            mixamorig1_RightHandThumb4,
            mixamorig1_RightHandIndex1,
            mixamorig1_RightHandIndex2,
            mixamorig1_RightHandIndex3,
            mixamorig1_RightHandIndex4,
            mixamorig1_RightHandMiddle1,
            mixamorig1_RightHandMiddle2,
            mixamorig1_RightHandMiddle3,
            mixamorig1_RightHandMiddle4,
            mixamorig1_RightHandRing1,
            mixamorig1_RightHandRing2,
            mixamorig1_RightHandRing3,
            mixamorig1_RightHandRing4,
            mixamorig1_RightHandPinky1,
            mixamorig1_RightHandPinky2,
            mixamorig1_RightHandPinky3,
            mixamorig1_RightHandPinky4
        ]
        inverseBindPoses: [
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -131.594, 0, 0.0774397, 0.996997, -8.45387, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -147.755, 0, 4.16334e-17, 1, 2.99724, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -154.87, 0, 4.16334e-17, 1, 0.62619, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -177.412, 0, 4.16334e-17, 1, -6.88569, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0184041, -0.0773715, -0.996832, 8.44518, 0.971315, -0.237796, 0.00052413, 27.8165, -0.237083, -0.968229, 0.0795285, 143.31, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0526133, -0.0689456, -0.996232, 7.97655, 0.997787, -0.0442505, -0.049633, -15.15, -0.0406617, -0.996639, 0.0711212, 143.14, 0, 0, 0, 1),
            Qt.matrix4x4(0.0572789, -0.0733881, -0.995657, 3.4941, 0.998043, 0.0292561, 0.0552598, -50.341, 0.0250736, -0.996874, 0.0749203, 140.13, 0, 0, 0, 1),
            Qt.matrix4x4(0.0546355, 0.104463, -0.993027, -21.5869, 0.996085, -0.0749244, 0.046922, -58.7265, -0.0695003, -0.991702, -0.108147, 145.455, 0, 0, 0, 1),
            Qt.matrix4x4(0.594232, 0.0459219, -0.802982, -49.5203, 0.736556, -0.432098, 0.520363, 7.2377, -0.323071, -0.900657, -0.29059, 149.675, 0, 0, 0, 1),
            Qt.matrix4x4(0.594232, 0.0459219, -0.802982, -48.8461, 0.706341, -0.507287, 0.493703, 16.541, -0.384671, -0.860553, -0.333883, 148.806, 0, 0, 0, 1),
            Qt.matrix4x4(0.594232, 0.0459219, -0.802982, -48.8683, 0.755958, -0.372774, 0.538114, -9.09737, -0.27462, -0.926785, -0.256229, 149.124, 0, 0, 0, 1),
            Qt.matrix4x4(0.594232, 0.0459219, -0.802982, -49.5203, 0.755958, -0.372774, 0.538114, -11.5643, -0.27462, -0.926785, -0.256229, 149.124, 0, 0, 0, 1),
            Qt.matrix4x4(0.169957, 0.0950534, -0.980856, -25.7946, 0.981317, -0.107401, 0.159629, -62.5256, -0.0901712, -0.989662, -0.111531, 146.633, 0, 0, 0, 1),
            Qt.matrix4x4(0.169957, 0.0950535, -0.980856, -25.819, 0.958108, -0.24878, 0.141906, -43.977, -0.230529, -0.963885, -0.133353, 154.576, 0, 0, 0, 1),
            Qt.matrix4x4(0.169957, 0.0950535, -0.980856, -25.8111, 0.944729, -0.298889, 0.134732, -38.8896, -0.28036, -0.949542, -0.140598, 156.827, 0, 0, 0, 1),
            Qt.matrix4x4(0.169957, 0.0950534, -0.980856, -25.7946, 0.944729, -0.298889, 0.134732, -41.5618, -0.28036, -0.949542, -0.140598, 156.827, 0, 0, 0, 1),
            Qt.matrix4x4(0.0942643, 0.101396, -0.99037, -23.2605, 0.986268, -0.145018, 0.0790268, -57.9024, -0.135608, -0.98422, -0.113673, 149.954, 0, 0, 0, 1),
            Qt.matrix4x4(0.0942643, 0.101396, -0.99037, -23.2764, 0.958828, -0.276931, 0.0629095, -40.4902, -0.267886, -0.955525, -0.123326, 156.88, 0, 0, 0, 1),
            Qt.matrix4x4(0.0942643, 0.101396, -0.99037, -23.2663, 0.963839, -0.258365, 0.0652872, -46.7332, -0.249257, -0.960711, -0.122084, 156.004, 0, 0, 0, 1),
            Qt.matrix4x4(0.0942643, 0.101396, -0.99037, -23.2605, 0.963839, -0.258365, 0.0652872, -49.6294, -0.249257, -0.960711, -0.122084, 156.004, 0, 0, 0, 1),
            Qt.matrix4x4(0.0210005, 0.106931, -0.994045, -20.4393, 0.973556, -0.228412, -0.00400293, -45.2393, -0.22748, -0.967674, -0.1089, 154.863, 0, 0, 0, 1),
            Qt.matrix4x4(0.0210005, 0.106931, -0.994045, -20.4385, 0.962445, -0.271333, -0.00885472, -41.1549, -0.270664, -0.956527, -0.108613, 156.854, 0, 0, 0, 1),
            Qt.matrix4x4(0.0210005, 0.106931, -0.994045, -20.4322, 0.987574, -0.157106, 0.00396368, -62.0246, -0.155747, -0.981776, -0.108901, 150.611, 0, 0, 0, 1),
            Qt.matrix4x4(0.0210005, 0.106931, -0.994045, -20.4393, 0.987574, -0.157106, 0.00396368, -64.4255, -0.155747, -0.981776, -0.108901, 150.611, 0, 0, 0, 1),
            Qt.matrix4x4(0.0238075, 0.10673, -0.994003, -22.9383, 0.986492, -0.163699, 0.0060507, -54.3922, -0.162071, -0.98072, -0.109185, 151.129, 0, 0, 0, 1),
            Qt.matrix4x4(0.0238075, 0.10673, -0.994003, -22.9525, 0.932405, -0.361042, -0.0164342, -24.9879, -0.360631, -0.926422, -0.108111, 159.628, 0, 0, 0, 1),
            Qt.matrix4x4(0.0238075, 0.10673, -0.994003, -22.9417, 0.95651, -0.291578, -0.00839826, -39.0118, -0.290726, -0.950574, -0.10903, 157.174, 0, 0, 0, 1),
            Qt.matrix4x4(0.0238075, 0.10673, -0.994003, -22.9383, 0.95651, -0.291578, -0.00839826, -41.0655, -0.290726, -0.950574, -0.10903, 157.174, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0194796, 0.0773705, 0.996812, -8.44508, -0.971315, -0.237796, -0.000524111, 27.8134, 0.236997, -0.968229, 0.0797833, 143.311, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0502847, 0.0697875, 0.996294, -8.02366, -0.997901, -0.0442554, -0.0472658, -15.1458, 0.0407928, -0.99658, 0.0718664, 143.138, 0, 0, 0, 1),
            Qt.matrix4x4(0.0514772, 0.073927, 0.995934, -3.87573, -0.998349, 0.0292652, 0.0494297, -50.383, -0.025492, -0.996834, 0.0753114, 140.104, 0, 0, 0, 1),
            Qt.matrix4x4(0.063776, -0.0961257, 0.993324, 21.1396, -0.995476, -0.0763667, 0.0565241, -58.4451, 0.0704235, -0.992435, -0.100561, 145.636, 0, 0, 0, 1),
            Qt.matrix4x4(0.601203, -0.0382164, 0.798182, 48.9743, -0.734236, -0.420613, 0.5329, 5.93363, 0.31536, -0.906435, -0.280933, 149.958, 0, 0, 0, 1),
            Qt.matrix4x4(0.601203, -0.0382164, 0.798182, 48.2978, -0.691545, -0.525376, 0.495728, 20.362, 0.4004, -0.850012, -0.342286, 148.591, 0, 0, 0, 1),
            Qt.matrix4x4(0.601203, -0.0382164, 0.798182, 48.3493, -0.746556, -0.383072, 0.543977, -6.85723, 0.284972, -0.922928, -0.258835, 149.41, 0, 0, 0, 1),
            Qt.matrix4x4(0.601203, -0.0382164, 0.798182, 48.9743, -0.746556, -0.383072, 0.543977, -9.50125, 0.284972, -0.922928, -0.258835, 149.41, 0, 0, 0, 1),
            Qt.matrix4x4(0.163162, -0.0879934, 0.982667, 24.2287, -0.980858, -0.121765, 0.151958, -60.4659, 0.106283, -0.988651, -0.106176, 147.766, 0, 0, 0, 1),
            Qt.matrix4x4(0.163162, -0.0879934, 0.982667, 24.2465, -0.965502, -0.219116, 0.140691, -48.7603, 0.202938, -0.971723, -0.120709, 153.352, 0, 0, 0, 1),
            Qt.matrix4x4(0.163162, -0.0879934, 0.982667, 24.2467, -0.931752, -0.34121, 0.124155, -31.8931, 0.324371, -0.93586, -0.137661, 158.713, 0, 0, 0, 1),
            Qt.matrix4x4(0.163162, -0.0879934, 0.982667, 24.2287, -0.931752, -0.34121, 0.124155, -34.525, 0.324371, -0.93586, -0.137661, 158.713, 0, 0, 0, 1),
            Qt.matrix4x4(0.0707669, -0.0955869, 0.992902, 20.5556, -0.98801, -0.143643, 0.0565897, -58.2193, 0.137214, -0.985003, -0.104606, 150.212, 0, 0, 0, 1),
            Qt.matrix4x4(0.0707669, -0.0955869, 0.992903, 20.5646, -0.962374, -0.268343, 0.0427576, -41.9506, 0.262352, -0.958569, -0.11098, 156.859, 0, 0, 0, 1),
            Qt.matrix4x4(0.0707669, -0.0955869, 0.992903, 20.5558, -0.977001, -0.207369, 0.0496702, -54.9847, 0.201149, -0.973582, -0.108063, 153.698, 0, 0, 0, 1),
            Qt.matrix4x4(0.0707669, -0.0955869, 0.992903, 20.5556, -0.977001, -0.207369, 0.0496702, -57.8682, 0.201149, -0.973582, -0.108063, 153.698, 0, 0, 0, 1),
            Qt.matrix4x4(0.0479409, -0.0973277, 0.994097, 21.3288, -0.969224, -0.245127, 0.0227421, -42.5831, 0.241466, -0.964593, -0.106084, 155.597, 0, 0, 0, 1),
            Qt.matrix4x4(0.0479409, -0.0973277, 0.994097, 21.3215, -0.957475, -0.287955, 0.0179824, -38.4137, 0.284505, -0.952685, -0.106994, 157.469, 0, 0, 0, 1),
            Qt.matrix4x4(0.0479409, -0.0973277, 0.994097, 21.3096, -0.997342, 0.0500029, 0.052993, -91.787, -0.0548654, -0.993995, -0.0946718, 134.396, 0, 0, 0, 1),
            Qt.matrix4x4(0.0479409, -0.0973277, 0.994097, 21.3288, -0.997342, 0.0500029, 0.052993, -94.0149, -0.0548654, -0.993995, -0.0946718, 134.396, 0, 0, 0, 1),
            Qt.matrix4x4(0.0174796, -0.0995683, 0.994877, 21.3988, -0.992296, -0.123789, 0.00504537, -60.5787, 0.122652, -0.987301, -0.100965, 148.877, 0, 0, 0, 1),
            Qt.matrix4x4(0.0174796, -0.0995683, 0.994877, 21.4175, -0.939195, -0.342923, -0.0178187, -28.1307, 0.34294, -0.934072, -0.0995082, 159.302, 0, 0, 0, 1),
            Qt.matrix4x4(0.0174796, -0.0995683, 0.994877, 21.4125, -0.908246, -0.417639, -0.0258401, -17.3842, 0.418072, -0.903141, -0.0977327, 161.246, 0, 0, 0, 1),
            Qt.matrix4x4(0.0174796, -0.0995683, 0.994877, 21.3988, -0.908246, -0.417639, -0.0258401, -19.4025, 0.418072, -0.903141, -0.0977327, 161.246, 0, 0, 0, 1)
        ]
    }
    Skin {
        id: skin77
        joints: [
            mixamorig1_LeftUpLeg,
            mixamorig1_LeftLeg,
            mixamorig1_LeftFoot,
            mixamorig1_LeftToeBase,
            mixamorig1_LeftToe_End,
            mixamorig1_RightUpLeg,
            mixamorig1_RightLeg,
            mixamorig1_RightFoot,
            mixamorig1_RightToeBase,
            mixamorig1_RightToe_End
        ]
        inverseBindPoses: [
            Qt.matrix4x4(-0.996597, -0.0822282, -0.00570366, 16.0498, 0.0824258, -0.994208, -0.068962, 87.7221, 0, -0.0691975, 0.997603, 4.76402, 0, 0, 0, 1),
            Qt.matrix4x4(-0.997117, -0.0757027, -0.00525102, 15.7424, 0.0758589, -0.99619, -0.0430223, 47.0152, -0.00197412, -0.0432966, 0.99906, 3.54213, 0, 0, 0, 1),
            Qt.matrix4x4(-0.997087, -0.0761319, 0.00474126, 15.777, 0.0440578, -0.524048, 0.850548, 7.37857, -0.0622692, 0.848279, 0.525875, -6.24491, 0, 0, 0, 1),
            Qt.matrix4x4(-0.994236, 0.0603005, 0.0886536, 14.5773, 0.0916742, 0.0493155, 0.994567, -12.6619, 0.0556009, 0.996961, -0.0545592, -1.83496, 0, 0, 0, 1),
            Qt.matrix4x4(-0.994236, 0.0603005, 0.0886536, 14.5773, 0.0916742, 0.0493155, 0.994567, -20.0993, 0.0556009, 0.996961, -0.0545592, -1.83496, 0, 0, 0, 1),
            Qt.matrix4x4(-0.996597, 0.0822318, 0.00567773, -16.051, -0.0824276, -0.99423, -0.068647, 87.735, 0, -0.0688814, 0.997625, 4.5701, 0, 0, 0, 1),
            Qt.matrix4x4(-0.997114, 0.0757429, 0.0052297, -15.7452, -0.0758812, -0.996486, -0.0354516, 47.0464, 0.00252612, -0.0357461, 0.999358, 3.00643, 0, 0, 0, 1),
            Qt.matrix4x4(-0.997087, 0.0761052, -0.00500904, -15.7752, -0.0457039, -0.543626, 0.838082, 7.12722, 0.0610593, 0.83587, 0.545521, -6.32893, 0, 0, 0, 1),
            Qt.matrix4x4(-0.994451, -0.0548161, -0.089788, -14.599, -0.0925343, 0.0498026, 0.994463, -12.4276, -0.0500409, 0.997254, -0.0545986, -1.76123, 0, 0, 0, 1),
            Qt.matrix4x4(-0.994451, -0.0548161, -0.089788, -14.599, -0.0925343, 0.0498026, 0.994463, -19.7957, -0.0500409, 0.997254, -0.0545986, -1.76123, 0, 0, 0, 1)
        ]
    }
    Skin {
        id: skin80
        joints: [
            mixamorig1_Spine2,
            mixamorig1_Neck,
            mixamorig1_Head,
            mixamorig1_HeadTop_End,
            mixamorig1_LeftShoulder,
            mixamorig1_RightShoulder
        ]
        inverseBindPoses: [
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -131.594, 0, 0.0774397, 0.996997, -8.45387, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -147.755, 0, 4.16334e-17, 1, 2.99724, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -154.87, 0, 4.16334e-17, 1, 0.62619, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -177.412, 0, 4.16334e-17, 1, -6.88569, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0184041, -0.0773715, -0.996832, 8.44518, 0.971315, -0.237796, 0.00052413, 27.8165, -0.237083, -0.968229, 0.0795285, 143.31, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0194796, 0.0773705, 0.996812, -8.44508, -0.971315, -0.237796, -0.000524111, 27.8134, 0.236997, -0.968229, 0.0797833, 143.311, 0, 0, 0, 1)
        ]
    }
    Skin {
        id: skin83
        joints: [
            mixamorig1_Hips,
            mixamorig1_Spine,
            mixamorig1_Spine1,
            mixamorig1_Spine2,
            mixamorig1_Neck,
            mixamorig1_Head,
            mixamorig1_LeftShoulder,
            mixamorig1_LeftArm,
            mixamorig1_RightShoulder,
            mixamorig1_RightArm,
            mixamorig1_LeftUpLeg,
            mixamorig1_RightUpLeg
        ]
        inverseBindPoses: [
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, 0, -94.751, 0, 0, 1, -1.11975, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -105.013, 0, 0.0774397, 0.996997, -8.45388, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -117.417, 0, 0.0774397, 0.996997, -8.45388, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -131.594, 0, 0.0774397, 0.996997, -8.45387, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -147.755, 0, 4.16334e-17, 1, 2.99724, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -154.87, 0, 4.16334e-17, 1, 0.62619, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0184041, -0.0773715, -0.996832, 8.44518, 0.971315, -0.237796, 0.00052413, 27.8165, -0.237083, -0.968229, 0.0795285, 143.31, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0526133, -0.0689456, -0.996232, 7.97655, 0.997787, -0.0442505, -0.049633, -15.15, -0.0406617, -0.996639, 0.0711212, 143.14, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0194796, 0.0773705, 0.996812, -8.44508, -0.971315, -0.237796, -0.000524111, 27.8134, 0.236997, -0.968229, 0.0797833, 143.311, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0502847, 0.0697875, 0.996294, -8.02366, -0.997901, -0.0442554, -0.0472658, -15.1458, 0.0407928, -0.99658, 0.0718664, 143.138, 0, 0, 0, 1),
            Qt.matrix4x4(-0.996597, -0.0822282, -0.00570366, 16.0498, 0.0824258, -0.994208, -0.068962, 87.7221, 0, -0.0691975, 0.997603, 4.76402, 0, 0, 0, 1),
            Qt.matrix4x4(-0.996597, 0.0822318, 0.00567773, -16.051, -0.0824276, -0.99423, -0.068647, 87.735, 0, -0.0688814, 0.997625, 4.5701, 0, 0, 0, 1)
        ]
    }
    Skin {
        id: skin86
        joints: [
            mixamorig1_Hips,
            mixamorig1_Spine,
            mixamorig1_Spine1,
            mixamorig1_Spine2,
            mixamorig1_Neck,
            mixamorig1_Head,
            mixamorig1_LeftShoulder,
            mixamorig1_LeftArm,
            mixamorig1_LeftForeArm,
            mixamorig1_LeftHand,
            mixamorig1_LeftHandThumb1,
            mixamorig1_LeftHandThumb2,
            mixamorig1_LeftHandThumb3,
            mixamorig1_RightShoulder,
            mixamorig1_RightArm,
            mixamorig1_RightForeArm,
            mixamorig1_RightHand,
            mixamorig1_RightHandThumb1,
            mixamorig1_RightHandThumb2,
            mixamorig1_RightHandThumb3
        ]
        inverseBindPoses: [
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, 0, -94.751, 0, 0, 1, -1.11975, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -105.013, 0, 0.0774397, 0.996997, -8.45388, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -117.417, 0, 0.0774397, 0.996997, -8.45388, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -131.594, 0, 0.0774397, 0.996997, -8.45387, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -147.755, 0, 4.16334e-17, 1, 2.99724, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -154.87, 0, 4.16334e-17, 1, 0.62619, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0184041, -0.0773715, -0.996832, 8.44518, 0.971315, -0.237796, 0.00052413, 27.8165, -0.237083, -0.968229, 0.0795285, 143.31, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0526133, -0.0689456, -0.996232, 7.97655, 0.997787, -0.0442505, -0.049633, -15.15, -0.0406617, -0.996639, 0.0711212, 143.14, 0, 0, 0, 1),
            Qt.matrix4x4(0.0572789, -0.0733881, -0.995657, 3.4941, 0.998043, 0.0292561, 0.0552598, -50.341, 0.0250736, -0.996874, 0.0749203, 140.13, 0, 0, 0, 1),
            Qt.matrix4x4(0.0546355, 0.104463, -0.993027, -21.5869, 0.996085, -0.0749244, 0.046922, -58.7265, -0.0695003, -0.991702, -0.108147, 145.455, 0, 0, 0, 1),
            Qt.matrix4x4(0.594232, 0.0459219, -0.802982, -49.5203, 0.736556, -0.432098, 0.520363, 7.2377, -0.323071, -0.900657, -0.29059, 149.675, 0, 0, 0, 1),
            Qt.matrix4x4(0.594232, 0.0459219, -0.802982, -48.8461, 0.706341, -0.507287, 0.493703, 16.541, -0.384671, -0.860553, -0.333883, 148.806, 0, 0, 0, 1),
            Qt.matrix4x4(0.594232, 0.0459219, -0.802982, -48.8683, 0.755958, -0.372774, 0.538114, -9.09737, -0.27462, -0.926785, -0.256229, 149.124, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0194796, 0.0773705, 0.996812, -8.44508, -0.971315, -0.237796, -0.000524111, 27.8134, 0.236997, -0.968229, 0.0797833, 143.311, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0502847, 0.0697875, 0.996294, -8.02366, -0.997901, -0.0442554, -0.0472658, -15.1458, 0.0407928, -0.99658, 0.0718664, 143.138, 0, 0, 0, 1),
            Qt.matrix4x4(0.0514772, 0.073927, 0.995934, -3.87573, -0.998349, 0.0292652, 0.0494297, -50.383, -0.025492, -0.996834, 0.0753114, 140.104, 0, 0, 0, 1),
            Qt.matrix4x4(0.063776, -0.0961257, 0.993324, 21.1396, -0.995476, -0.0763667, 0.0565241, -58.4451, 0.0704235, -0.992435, -0.100561, 145.636, 0, 0, 0, 1),
            Qt.matrix4x4(0.601203, -0.0382164, 0.798182, 48.9743, -0.734236, -0.420613, 0.5329, 5.93363, 0.31536, -0.906435, -0.280933, 149.958, 0, 0, 0, 1),
            Qt.matrix4x4(0.601203, -0.0382164, 0.798182, 48.2978, -0.691545, -0.525376, 0.495728, 20.362, 0.4004, -0.850012, -0.342286, 148.591, 0, 0, 0, 1),
            Qt.matrix4x4(0.601203, -0.0382164, 0.798182, 48.3493, -0.746556, -0.383072, 0.543977, -6.85723, 0.284972, -0.922928, -0.258835, 149.41, 0, 0, 0, 1)
        ]
    }
    Skin {
        id: skin89
        joints: [
            mixamorig1_Hips,
            mixamorig1_Spine,
            mixamorig1_Spine1,
            mixamorig1_LeftUpLeg,
            mixamorig1_LeftLeg,
            mixamorig1_LeftFoot,
            mixamorig1_LeftToeBase,
            mixamorig1_LeftToe_End,
            mixamorig1_RightUpLeg,
            mixamorig1_RightLeg,
            mixamorig1_RightFoot,
            mixamorig1_RightToeBase,
            mixamorig1_RightToe_End
        ]
        inverseBindPoses: [
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, 0, -94.751, 0, 0, 1, -1.11975, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -105.013, 0, 0.0774397, 0.996997, -8.45388, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -117.417, 0, 0.0774397, 0.996997, -8.45388, 0, 0, 0, 1),
            Qt.matrix4x4(-0.996597, -0.0822282, -0.00570366, 16.0498, 0.0824258, -0.994208, -0.068962, 87.7221, 0, -0.0691975, 0.997603, 4.76402, 0, 0, 0, 1),
            Qt.matrix4x4(-0.997117, -0.0757027, -0.00525102, 15.7424, 0.0758589, -0.99619, -0.0430223, 47.0152, -0.00197412, -0.0432966, 0.99906, 3.54213, 0, 0, 0, 1),
            Qt.matrix4x4(-0.997087, -0.0761319, 0.00474126, 15.777, 0.0440578, -0.524048, 0.850548, 7.37857, -0.0622692, 0.848279, 0.525875, -6.24491, 0, 0, 0, 1),
            Qt.matrix4x4(-0.994236, 0.0603005, 0.0886536, 14.5773, 0.0916742, 0.0493155, 0.994567, -12.6619, 0.0556009, 0.996961, -0.0545592, -1.83496, 0, 0, 0, 1),
            Qt.matrix4x4(-0.994236, 0.0603005, 0.0886536, 14.5773, 0.0916742, 0.0493155, 0.994567, -20.0993, 0.0556009, 0.996961, -0.0545592, -1.83496, 0, 0, 0, 1),
            Qt.matrix4x4(-0.996597, 0.0822318, 0.00567773, -16.051, -0.0824276, -0.99423, -0.068647, 87.735, 0, -0.0688814, 0.997625, 4.5701, 0, 0, 0, 1),
            Qt.matrix4x4(-0.997114, 0.0757429, 0.0052297, -15.7452, -0.0758812, -0.996486, -0.0354516, 47.0464, 0.00252612, -0.0357461, 0.999358, 3.00643, 0, 0, 0, 1),
            Qt.matrix4x4(-0.997087, 0.0761052, -0.00500904, -15.7752, -0.0457039, -0.543626, 0.838082, 7.12722, 0.0610593, 0.83587, 0.545521, -6.32893, 0, 0, 0, 1),
            Qt.matrix4x4(-0.994451, -0.0548161, -0.089788, -14.599, -0.0925343, 0.0498026, 0.994463, -12.4276, -0.0500409, 0.997254, -0.0545986, -1.76123, 0, 0, 0, 1),
            Qt.matrix4x4(-0.994451, -0.0548161, -0.089788, -14.599, -0.0925343, 0.0498026, 0.994463, -19.7957, -0.0500409, 0.997254, -0.0545986, -1.76123, 0, 0, 0, 1)
        ]
    }
    PrincipledMaterial {
        id: ch17_hair_material
        objectName: "Ch17_hair"
        baseColor: "#ffcccccc"
        baseColorMap: ____________home_app_mixamo_mini_tmp_skins_e805cd95_6d9b_4c97_b530_b57dae5f978b_fbm_Ch17_1002_Diffuse_png_texture
        roughness: 0.5527864098548889
        opacityMap: ____________home_app_mixamo_mini_tmp_skins_e805cd95_6d9b_4c97_b530_b57dae5f978b_fbm_Ch17_1002_Diffuse_png_texture
        alphaMode: PrincipledMaterial.Mask
        alphaCutoff: 0.45
    }
    Skin {
        id: skin95
        joints: [
            mixamorig1_Spine2,
            mixamorig1_Neck,
            mixamorig1_Head,
            mixamorig1_HeadTop_End,
            mixamorig1_LeftShoulder,
            mixamorig1_RightShoulder
        ]
        inverseBindPoses: [
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -131.594, 0, 0.0774397, 0.996997, -8.45387, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -147.755, 0, 4.16334e-17, 1, 2.99724, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -154.87, 0, 4.16334e-17, 1, 0.62619, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -177.412, 0, 4.16334e-17, 1, -6.88569, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0184041, -0.0773715, -0.996832, 8.44518, 0.971315, -0.237796, 0.00052413, 27.8165, -0.237083, -0.968229, 0.0795285, 143.31, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0194796, 0.0773705, 0.996812, -8.44508, -0.971315, -0.237796, -0.000524111, 27.8134, 0.236997, -0.968229, 0.0797833, 143.311, 0, 0, 0, 1)
        ]
    }
    Skin {
        id: skin98
        joints: [
            mixamorig1_Spine2,
            mixamorig1_Neck,
            mixamorig1_Head,
            mixamorig1_HeadTop_End,
            mixamorig1_LeftShoulder,
            mixamorig1_LeftArm,
            mixamorig1_RightShoulder,
            mixamorig1_RightArm
        ]
        inverseBindPoses: [
            Qt.matrix4x4(1, 0, 0, 0, 0, 0.996997, -0.0774397, -131.594, 0, 0.0774397, 0.996997, -8.45387, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -147.755, 0, 4.16334e-17, 1, 2.99724, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -154.87, 0, 4.16334e-17, 1, 0.62619, 0, 0, 0, 1),
            Qt.matrix4x4(1, 0, 0, 0, 0, 1, -4.16334e-17, -177.412, 0, 4.16334e-17, 1, -6.88569, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0184041, -0.0773715, -0.996832, 8.44518, 0.971315, -0.237796, 0.00052413, 27.8165, -0.237083, -0.968229, 0.0795285, 143.31, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0526133, -0.0689456, -0.996232, 7.97655, 0.997787, -0.0442505, -0.049633, -15.15, -0.0406617, -0.996639, 0.0711212, 143.14, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0194796, 0.0773705, 0.996812, -8.44508, -0.971315, -0.237796, -0.000524111, 27.8134, 0.236997, -0.968229, 0.0797833, 143.311, 0, 0, 0, 1),
            Qt.matrix4x4(-0.0502847, 0.0697875, 0.996294, -8.02366, -0.997901, -0.0442554, -0.0472658, -15.1458, 0.0407928, -0.99658, 0.0718664, 143.138, 0, 0, 0, 1)
        ]
    }

    // Nodes:
    Node {
        id: rootNode
        objectName: "RootNode"
        Node {
            id: mixamorig1_Hips
            objectName: "mixamorig1:Hips"
            position: Qt.vector3d(0, 94.751, 1.11975)
            Node {
                id: mixamorig1_Spine
                objectName: "mixamorig1:Spine"
                position: Qt.vector3d(0, 10.6008, -0.823398)
                rotation: Qt.quaternion(0.999249, -0.0387489, 0, 0)
                Node {
                    id: mixamorig1_Spine1
                    objectName: "mixamorig1:Spine1"
                    position: Qt.vector3d(0, 12.4049, -4.54186e-08)
                    Node {
                        id: mixamorig1_Spine2
                        objectName: "mixamorig1:Spine2"
                        position: Qt.vector3d(0, 14.177, -5.01522e-08)
                        Node {
                            id: mixamorig1_Neck
                            objectName: "mixamorig1:Neck"
                            position: Qt.vector3d(0, 15.9491, -1.01263e-06)
                            rotation: Qt.quaternion(0.999249, 0.0387489, 0, 0)
                            Node {
                                id: mixamorig1_Head
                                objectName: "mixamorig1:Head"
                                position: Qt.vector3d(0, 7.11502, 2.37105)
                                Node {
                                    id: mixamorig1_HeadTop_End
                                    objectName: "mixamorig1:HeadTop_End"
                                    position: Qt.vector3d(0, 22.5416, 7.51188)
                                }
                            }
                        }
                        Node {
                            id: mixamorig1_LeftShoulder
                            objectName: "mixamorig1:LeftShoulder"
                            position: Qt.vector3d(7.11325, 14.2239, -0.13015)
                            rotation: Qt.quaternion(-0.432662, -0.551001, -0.44073, 0.561212)
                            scale: Qt.vector3d(1, 1, 1)
                            Node {
                                id: mixamorig1_LeftArm
                                objectName: "mixamorig1:LeftArm"
                                position: Qt.vector3d(1.11639e-08, 14.6638, 1.44481e-07)
                                rotation: Qt.quaternion(0.994901, -0.0993063, 0.00174989, -0.0175312)
                                scale: Qt.vector3d(1, 1, 1)
                                Node {
                                    id: mixamorig1_LeftForeArm
                                    objectName: "mixamorig1:LeftForeArm"
                                    position: Qt.vector3d(-5.31072e-08, 25.2281, -6.92182e-09)
                                    rotation: Qt.quaternion(0.997946, -0.0328729, -0.00181048, 0.0549619)
                                    scale: Qt.vector3d(1, 1, 1)
                                    Node {
                                        id: mixamorig1_LeftHand
                                        objectName: "mixamorig1:LeftHand"
                                        position: Qt.vector3d(-4.28854e-08, 23.302, -1.86865e-08)
                                        rotation: Qt.quaternion(0.99467, 0.0521618, 0.0888837, -0.00329875)
                                        scale: Qt.vector3d(1, 1, 1)
                                        Node {
                                            id: mixamorig1_LeftHandThumb1
                                            objectName: "mixamorig1:LeftHandThumb1"
                                            position: Qt.vector3d(-2.94614, 2.9343, 1.38031)
                                            rotation: Qt.quaternion(0.94501, 0.15582, 0.0467794, 0.283705)
                                            Node {
                                                id: mixamorig1_LeftHandThumb2
                                                objectName: "mixamorig1:LeftHandThumb2"
                                                position: Qt.vector3d(-0.67425, 3.43951, 1.37903e-07)
                                                rotation: Qt.quaternion(0.99909, 0.0426533, 0, 0)
                                                scale: Qt.vector3d(1, 1, 1)
                                                Node {
                                                    id: mixamorig1_LeftHandThumb3
                                                    objectName: "mixamorig1:LeftHandThumb3"
                                                    position: Qt.vector3d(0.0222009, 3.21633, -1.01626e-07)
                                                    rotation: Qt.quaternion(0.99718, -0.0750469, 0, 0)
                                                    Node {
                                                        id: mixamorig1_LeftHandThumb4
                                                        objectName: "mixamorig1:LeftHandThumb4"
                                                        position: Qt.vector3d(0.65205, 2.46689, 1.93494e-08)
                                                    }
                                                }
                                            }
                                        }
                                        Node {
                                            id: mixamorig1_LeftHandIndex1
                                            objectName: "mixamorig1:LeftHandIndex1"
                                            position: Qt.vector3d(-3.58573, 9.42302, 0.170232)
                                            rotation: Qt.quaternion(0.998251, 0.0105048, 0.000612116, 0.0581683)
                                            scale: Qt.vector3d(1, 1, 1)
                                            Node {
                                                id: mixamorig1_LeftHandIndex2
                                                objectName: "mixamorig1:LeftHandIndex2"
                                                position: Qt.vector3d(0.0243532, 3.25019, 1.41773e-08)
                                                rotation: Qt.quaternion(0.997391, 0.0721818, 0, 0)
                                                Node {
                                                    id: mixamorig1_LeftHandIndex3
                                                    objectName: "mixamorig1:LeftHandIndex3"
                                                    position: Qt.vector3d(-0.00783214, 3.06766, -3.0716e-08)
                                                    rotation: Qt.quaternion(0.999657, 0.0261791, 0, 0)
                                                    Node {
                                                        id: mixamorig1_LeftHandIndex4
                                                        objectName: "mixamorig1:LeftHandIndex4"
                                                        position: Qt.vector3d(-0.016521, 2.6721, 3.78369e-08)
                                                    }
                                                }
                                            }
                                        }
                                        Node {
                                            id: mixamorig1_LeftHandMiddle1
                                            objectName: "mixamorig1:LeftHandMiddle1"
                                            position: Qt.vector3d(-1.04435, 9.92476, -0.301183)
                                            rotation: Qt.quaternion(0.999244, 0.0333729, 0.000664853, 0.0199069)
                                            Node {
                                                id: mixamorig1_LeftHandMiddle2
                                                objectName: "mixamorig1:LeftHandMiddle2"
                                                position: Qt.vector3d(0.0159478, 3.45428, 3.02965e-08)
                                                rotation: Qt.quaternion(0.997696, 0.0678489, 0, 0)
                                                Node {
                                                    id: mixamorig1_LeftHandMiddle3
                                                    objectName: "mixamorig1:LeftHandMiddle3"
                                                    position: Qt.vector3d(-0.0100687, 3.21149, -7.51946e-08)
                                                    rotation: Qt.quaternion(0.999953, -0.00968829, 0, 0)
                                                    scale: Qt.vector3d(1, 1, 1)
                                                    Node {
                                                        id: mixamorig1_LeftHandMiddle4
                                                        objectName: "mixamorig1:LeftHandMiddle4"
                                                        position: Qt.vector3d(-0.00587916, 2.89619, -4.40368e-08)
                                                    }
                                                }
                                            }
                                        }
                                        Node {
                                            id: mixamorig1_LeftHandRing1
                                            objectName: "mixamorig1:LeftHandRing1"
                                            position: Qt.vector3d(1.17971, 9.8739, -0.224346)
                                            rotation: Qt.quaternion(0.996661, 0.0798878, -0.00134793, -0.0168165)
                                            scale: Qt.vector3d(1, 1, 1)
                                            Node {
                                                id: mixamorig1_LeftHandRing2
                                                objectName: "mixamorig1:LeftHandRing2"
                                                position: Qt.vector3d(-0.000830439, 2.8687, 3.58813e-08)
                                                rotation: Qt.quaternion(0.999751, 0.0223002, 0, 0)
                                                Node {
                                                    id: mixamorig1_LeftHandRing3
                                                    objectName: "mixamorig1:LeftHandRing3"
                                                    position: Qt.vector3d(-0.00631645, 2.7504, 5.43249e-08)
                                                    rotation: Qt.quaternion(0.998268, -0.0588292, 0, 0)
                                                    scale: Qt.vector3d(1, 1, 1)
                                                    Node {
                                                        id: mixamorig1_LeftHandRing4
                                                        objectName: "mixamorig1:LeftHandRing4"
                                                        position: Qt.vector3d(0.00714689, 2.40092, -2.74844e-08)
                                                    }
                                                }
                                            }
                                        }
                                        Node {
                                            id: mixamorig1_LeftHandPinky1
                                            objectName: "mixamorig1:LeftHandPinky1"
                                            position: Qt.vector3d(3.45037, 8.76132, 0.0481811)
                                            rotation: Qt.quaternion(0.998794, 0.0466074, -0.000720792, -0.0154465)
                                            Node {
                                                id: mixamorig1_LeftHandPinky2
                                                objectName: "mixamorig1:LeftHandPinky2"
                                                position: Qt.vector3d(0.0141303, 2.75153, -2.44003e-08)
                                                rotation: Qt.quaternion(0.994689, 0.102927, 0, 0)
                                                Node {
                                                    id: mixamorig1_LeftHandPinky3
                                                    objectName: "mixamorig1:LeftHandPinky3"
                                                    position: Qt.vector3d(-0.0107191, 2.29971, -2.24136e-08)
                                                    rotation: Qt.quaternion(0.999316, -0.0369828, 0, 0)
                                                    Node {
                                                        id: mixamorig1_LeftHandPinky4
                                                        objectName: "mixamorig1:LeftHandPinky4"
                                                        position: Qt.vector3d(-0.00341124, 2.05371, 6.10762e-08)
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Node {
                            id: mixamorig1_RightShoulder
                            objectName: "mixamorig1:RightShoulder"
                            position: Qt.vector3d(-7.11325, 14.2245, -0.137812)
                            rotation: Qt.quaternion(0.432448, 0.550681, -0.440986, 0.56149)
                            scale: Qt.vector3d(1, 1, 1)
                            Node {
                                id: mixamorig1_RightArm
                                objectName: "mixamorig1:RightArm"
                                position: Qt.vector3d(-1.21999e-08, 14.6638, 1.44399e-07)
                                rotation: Qt.quaternion(0.994942, -0.0991876, -0.00157375, 0.0157862)
                                Node {
                                    id: mixamorig1_RightForeArm
                                    objectName: "mixamorig1:RightForeArm"
                                    position: Qt.vector3d(4.14299e-08, 25.2252, 1.28649e-08)
                                    rotation: Qt.quaternion(0.998152, -0.0331443, 0.00169001, -0.0508953)
                                    scale: Qt.vector3d(1, 1, 1)
                                    Node {
                                        id: mixamorig1_RightHand
                                        objectName: "mixamorig1:RightHand"
                                        position: Qt.vector3d(-4.13014e-08, 23.2949, -4.04361e-09)
                                        rotation: Qt.quaternion(0.99496, 0.0527862, -0.085154, -0.00421839)
                                        scale: Qt.vector3d(1, 1, 1)
                                        Node {
                                            id: mixamorig1_RightHandThumb1
                                            objectName: "mixamorig1:RightHandThumb1"
                                            position: Qt.vector3d(2.91445, 2.8842, 1.3182)
                                            rotation: Qt.quaternion(0.945789, 0.151388, -0.0454155, -0.28373)
                                            Node {
                                                id: mixamorig1_RightHandThumb2
                                                objectName: "mixamorig1:RightHandThumb2"
                                                position: Qt.vector3d(0.676463, 3.37856, 9.04603e-08)
                                                rotation: Qt.quaternion(0.998226, 0.0595391, 0, 0)
                                                Node {
                                                    id: mixamorig1_RightHandThumb3
                                                    objectName: "mixamorig1:RightHandThumb3"
                                                    position: Qt.vector3d(-0.051512, 3.30043, 3.77171e-08)
                                                    rotation: Qt.quaternion(0.996794, -0.0800068, 0, 0)
                                                    Node {
                                                        id: mixamorig1_RightHandThumb4
                                                        objectName: "mixamorig1:RightHandThumb4"
                                                        position: Qt.vector3d(-0.62495, 2.64402, 1.91863e-08)
                                                    }
                                                }
                                            }
                                        }
                                        Node {
                                            id: mixamorig1_RightHandIndex1
                                            objectName: "mixamorig1:RightHandIndex1"
                                            position: Qt.vector3d(3.62505, 9.46785, 0.17466)
                                            rotation: Qt.quaternion(0.998576, 0.0182237, -0.000914945, -0.0501348)
                                            scale: Qt.vector3d(1, 1, 1)
                                            Node {
                                                id: mixamorig1_RightHandIndex2
                                                objectName: "mixamorig1:RightHandIndex2"
                                                position: Qt.vector3d(-0.0177915, 3.2477, -1.03524e-08)
                                                rotation: Qt.quaternion(0.998769, 0.0495981, 0, 0)
                                                Node {
                                                    id: mixamorig1_RightHandIndex3
                                                    objectName: "mixamorig1:RightHandIndex3"
                                                    position: Qt.vector3d(-0.000247158, 3.10645, -3.65671e-08)
                                                    rotation: Qt.quaternion(0.997958, 0.063874, 0, 0)
                                                    Node {
                                                        id: mixamorig1_RightHandIndex4
                                                        objectName: "mixamorig1:RightHandIndex4"
                                                        position: Qt.vector3d(0.0180388, 2.63184, 1.08227e-07)
                                                    }
                                                }
                                            }
                                        }
                                        Node {
                                            id: mixamorig1_RightHandMiddle1
                                            objectName: "mixamorig1:RightHandMiddle1"
                                            position: Qt.vector3d(1.06359, 9.89215, -0.317698)
                                            rotation: Qt.quaternion(0.999427, 0.0336619, -0.000118226, -0.00351013)
                                            scale: Qt.vector3d(1, 1, 1)
                                            Node {
                                                id: mixamorig1_RightHandMiddle2
                                                objectName: "mixamorig1:RightHandMiddle2"
                                                position: Qt.vector3d(-0.00900998, 3.43311, 6.87464e-09)
                                                rotation: Qt.quaternion(0.997948, 0.0640289, 0, 0)
                                                Node {
                                                    id: mixamorig1_RightHandMiddle3
                                                    objectName: "mixamorig1:RightHandMiddle3"
                                                    position: Qt.vector3d(0.00877917, 3.23357, 4.39586e-08)
                                                    rotation: Qt.quaternion(0.999502, -0.0315422, 0, 0)
                                                    scale: Qt.vector3d(1, 1, 1)
                                                    Node {
                                                        id: mixamorig1_RightHandMiddle4
                                                        objectName: "mixamorig1:RightHandMiddle4"
                                                        position: Qt.vector3d(0.000230817, 2.88346, -1.1436e-08)
                                                    }
                                                }
                                            }
                                        }
                                        Node {
                                            id: mixamorig1_RightHandRing1
                                            objectName: "mixamorig1:RightHandRing1"
                                            position: Qt.vector3d(-1.28062, 10.0263, -0.266612)
                                            rotation: Qt.quaternion(0.996204, 0.0866883, 0.000689171, 0.00791981)
                                            scale: Qt.vector3d(1, 1, 1)
                                            Node {
                                                id: mixamorig1_RightHandRing2
                                                objectName: "mixamorig1:RightHandRing2"
                                                position: Qt.vector3d(0.00731415, 2.82387, -8.3292e-08)
                                                rotation: Qt.quaternion(0.999751, 0.0223322, 0, 0)
                                                scale: Qt.vector3d(1, 1, 1)
                                                Node {
                                                    id: mixamorig1_RightHandRing3
                                                    objectName: "mixamorig1:RightHandRing3"
                                                    position: Qt.vector3d(0.0118549, 2.70337, 1.08517e-09)
                                                    rotation: Qt.quaternion(0.985263, -0.171048, 0, 0)
                                                    scale: Qt.vector3d(1, 1, 1)
                                                    Node {
                                                        id: mixamorig1_RightHandRing4
                                                        objectName: "mixamorig1:RightHandRing4"
                                                        position: Qt.vector3d(-0.019169, 2.22787, 3.80373e-09)
                                                    }
                                                }
                                            }
                                        }
                                        Node {
                                            id: mixamorig1_RightHandPinky1
                                            objectName: "mixamorig1:RightHandPinky1"
                                            position: Qt.vector3d(-3.40803, 8.79342, 0.142627)
                                            rotation: Qt.quaternion(0.999386, 0.026234, 0.000609451, 0.0232171)
                                            Node {
                                                id: mixamorig1_RightHandPinky2
                                                objectName: "mixamorig1:RightHandPinky2"
                                                position: Qt.vector3d(-0.0187148, 2.70013, 1.31711e-08)
                                                rotation: Qt.quaternion(0.993559, 0.113316, 0, 0)
                                                scale: Qt.vector3d(1, 1, 1)
                                                Node {
                                                    id: mixamorig1_RightHandPinky3
                                                    objectName: "mixamorig1:RightHandPinky3"
                                                    position: Qt.vector3d(0.00499899, 2.28948, 5.05269e-08)
                                                    rotation: Qt.quaternion(0.999174, 0.0406344, 0, 0)
                                                    Node {
                                                        id: mixamorig1_RightHandPinky4
                                                        objectName: "mixamorig1:RightHandPinky4"
                                                        position: Qt.vector3d(0.0137159, 2.0183, -1.18711e-08)
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Node {
                id: mixamorig1_LeftUpLeg
                objectName: "mixamorig1:LeftUpLeg"
                position: Qt.vector3d(8.76464, -5.8876, 0.268688)
                rotation: Qt.quaternion(-0.0412233, -0.00142799, -0.03459, 0.99855)
                Node {
                    id: mixamorig1_LeftLeg
                    objectName: "mixamorig1:LeftLeg"
                    position: Qt.vector3d(7.69111e-08, 40.9192, 1.10286e-07)
                    rotation: Qt.quaternion(0.99991, 0.0130084, -4.26795e-05, -0.00328063)
                    Node {
                        id: mixamorig1_LeftFoot
                        objectName: "mixamorig1:LeftFoot"
                        position: Qt.vector3d(8.21768e-09, 37.9605, 1.03432e-07)
                        rotation: Qt.quaternion(0.862776, 0.505562, -0.0043146, 0.00252823)
                        Node {
                            id: mixamorig1_LeftToeBase
                            objectName: "mixamorig1:LeftToeBase"
                            position: Qt.vector3d(1.37152e-08, 16.7742, -2.31689e-07)
                            rotation: Qt.quaternion(0.951951, 0.295592, -0.0764958, 0.0237528)
                            scale: Qt.vector3d(1, 1, 1)
                            Node {
                                id: mixamorig1_LeftToe_End
                                objectName: "mixamorig1:LeftToe_End"
                                position: Qt.vector3d(3.01482e-08, 7.43733, -1.99085e-08)
                            }
                        }
                    }
                }
            }
            Node {
                id: mixamorig1_RightUpLeg
                objectName: "mixamorig1:RightUpLeg"
                position: Qt.vector3d(-8.76464, -5.8876, 0.434882)
                rotation: Qt.quaternion(0.0412244, 0.00142149, -0.0344318, 0.998555)
                Node {
                    id: mixamorig1_RightLeg
                    objectName: "mixamorig1:RightLeg"
                    position: Qt.vector3d(5.07691e-08, 40.9183, -7.0299e-08)
                    rotation: Qt.quaternion(0.999856, 0.0166382, 5.42811e-05, 0.00326197)
                    Node {
                        id: mixamorig1_RightFoot
                        objectName: "mixamorig1:RightFoot"
                        position: Qt.vector3d(-6.31679e-08, 37.9492, -2.01562e-08)
                        rotation: Qt.quaternion(0.870469, 0.492196, 0.00445911, -0.00252135)
                        Node {
                            id: mixamorig1_RightToeBase
                            objectName: "mixamorig1:RightToeBase"
                            position: Qt.vector3d(-3.94457e-08, 16.1696, -3.41202e-07)
                            rotation: Qt.quaternion(0.948573, 0.306798, 0.074213, -0.0240028)
                            Node {
                                id: mixamorig1_RightToe_End
                                objectName: "mixamorig1:RightToe_End"
                                position: Qt.vector3d(-1.75764e-08, 7.36806, -8.85364e-10)
                            }
                        }
                    }
                }
            }
        }
        Model {
            id: ch17_Body
            objectName: "Ch17_Body"
            source: "meshes/ch17_Body_mesh.mesh"
            skin: skin
            materials: [
                ch17_body_material
            ]
        }
        Model {
            id: ch17_Boots
            objectName: "Ch17_Boots"
            source: "meshes/ch17_Boots_mesh.mesh"
            skin: skin77
            materials: [
                ch17_body_material
            ]
        }
        Model {
            id: ch17_Helmet
            objectName: "Ch17_Helmet"
            source: "meshes/ch17_Helmet_mesh.mesh"
            skin: skin80
            materials: [
                ch17_body_material
            ]
        }
        Model {
            id: ch17_Vest
            objectName: "Ch17_Vest"
            source: "meshes/ch17_Vest_mesh.mesh"
            skin: skin83
            materials: [
                ch17_body_material
            ]
        }
        Model {
            id: ch17_Shirt
            objectName: "Ch17_Shirt"
            source: "meshes/ch17_Shirt_mesh.mesh"
            skin: skin86
            materials: [
                ch17_body_material
            ]
        }
        Model {
            id: ch17_Pants
            objectName: "Ch17_Pants"
            source: "meshes/ch17_Pants_mesh.mesh"
            skin: skin89
            materials: [
                ch17_body_material
            ]
        }
        Model {
            id: ch17_Eyelashes
            objectName: "Ch17_Eyelashes"
            visible: false
            source: "meshes/ch17_Eyelashes_mesh.mesh"
            skin: skin95
            materials: [
                ch17_hair_material
            ]
        }
        Model {
            id: ch17_Hair
            objectName: "Ch17_Hair"
            source: "meshes/ch17_Hair_mesh.mesh"
            skin: skin98
            materials: [
                ch17_hair_material
            ]
        }
    }
}
