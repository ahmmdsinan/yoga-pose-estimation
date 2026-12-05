
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const startButton = document.getElementById("startButton");
const stopButton = document.getElementById("stopButton");

const placeholder = document.getElementById("placeholder");
const statusEl = document.getElementById("status");

const poseName = document.getElementById("poseName");
const confidenceText = document.getElementById("confidenceText");
const confidenceBar = document.getElementById("confidenceBar");

let landmarker = null;
let drawingUtils = null;
let connections = null;
let yogaModel = null;

let stream = null;
let animationId = null;
let isRunning = false;

let lastVideoTime = -1;
let lastInferenceTime = 0;

// ---------------- CONFIGURATION ----------------

const CONFIDENCE_THRESHOLD = 0.80;
const VISIBILITY_THRESHOLD = 0.40;
const INFERENCE_INTERVAL = 65;

// ---------------- LOAD AI MODEL ----------------

async function loadYogaModel() {

    if (yogaModel) return;

    const response = await fetch("./model.json", {
        cache: "no-store"
    });

    if (!response.ok) {
        throw new Error("Unable to load model.json");
    }

    const model = await response.json();

    if (
        model.input_size !== 66 ||
        model.labels.length !== 10 ||
        model.layers.length !== 3
    ) {
        throw new Error("Invalid yoga model");
    }

    yogaModel = model;

    console.log("Yoga AI model loaded");
}

// ---------------- INITIALIZE MEDIAPIPE ----------------

async function initializeMediaPipe() {

    if (landmarker) return;

    statusEl.textContent = "Loading AI pose detection...";

    const visionModule = await import(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/+esm"
    );

    const {
        PoseLandmarker,
        FilesetResolver,
        DrawingUtils
    } = visionModule;

    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
    );

    landmarker = await PoseLandmarker.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath:
                    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",

                delegate: "CPU"
            },

            runningMode: "VIDEO",
            numPoses: 1,

            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5
        }
    );

    drawingUtils = new DrawingUtils(ctx);
    connections = PoseLandmarker.POSE_CONNECTIONS;

    console.log("MediaPipe initialized");
}

// ---------------- ACTIVATION FUNCTIONS ----------------

function activate(values, activation) {

    switch (activation) {

        case "tanh":
            return values.map(value => Math.tanh(value));

        case "relu":
            return values.map(value => Math.max(0, value));

        case "sigmoid":
            return values.map(
                value => 1 / (1 + Math.exp(-value))
            );

        case "softmax":

            const maxValue = Math.max(...values);

            const expValues = values.map(
                value => Math.exp(value - maxValue)
            );

            const sum = expValues.reduce(
                (a, b) => a + b,
                0
            );

            return expValues.map(value => value / sum);

        case "linear":
            return values;

        default:
            throw new Error(
                "Unsupported activation: " + activation
            );
    }
}

// ---------------- FULL BODY VISIBILITY ----------------

function isFullBodyVisible(landmarks) {

    if (!landmarks || landmarks.length !== 33) {
        return false;
    }

    const inImage = index => {

        const point = landmarks[index];

        return Number.isFinite(point.x) &&
               Number.isFinite(point.y) &&
               point.x >= 0 &&
               point.x <= 1 &&
               point.y >= 0 &&
               point.y <= 1;
    };

    const visible = index => {

        return inImage(index) &&
            landmarks[index].visibility >= VISIBILITY_THRESHOLD;
    };

    // Wrists and ankles must be inside the camera frame.

    const requiredPoints = [15, 16, 27, 28];

    const insideFrame = requiredPoints.every(inImage);

    // Allow one side of the body to be partially hidden.

    const bodyGroups = [
        [11, 12], // Shoulders
        [23, 24], // Hips
        [15, 16], // Wrists
        [27, 28]  // Ankles
    ];

    const bodyVisible = bodyGroups.every(
        group => group.some(visible)
    );

    return insideFrame && bodyVisible;
}

// ---------------- AI PREDICTION ----------------

function predictYogaPose(landmarks) {

    // Extract the same 66 features used during Python training.

    const nose = landmarks[0];

    let features = [];

    for (const point of landmarks) {

        features.push(point.x - nose.x);
        features.push(point.y - nose.y);
    }

    if (
        features.length !== yogaModel.input_size ||
        !features.every(Number.isFinite)
    ) {
        throw new Error("Invalid pose landmarks");
    }

    // Run the trained neural network.

    for (const layer of yogaModel.layers) {

        const output = layer.biases.map(
            (bias, outputIndex) => {

                let sum = bias;

                for (
                    let inputIndex = 0;
                    inputIndex < features.length;
                    inputIndex++
                ) {

                    sum += features[inputIndex] *
                        layer.weights[inputIndex][outputIndex];
                }

                return sum;
            }
        );

        features = activate(output, layer.activation);
    }

    // Find the class with the highest confidence.

    let bestIndex = 0;

    for (let i = 1; i < features.length; i++) {

        if (features[i] > features[bestIndex]) {
            bestIndex = i;
        }
    }

    return {
        label: yogaModel.labels[bestIndex],
        confidence: features[bestIndex]
    };
}

// ---------------- FORMAT POSE NAMES ----------------

function formatPoseName(name) {

    const names = {

        "bow pose": "Bow Pose",

        "dancer pose": "Dancer Pose",

        "dolphin plank": "Dolphin Plank",

        "goddess pose": "Goddess Pose",

        "half moon phase pose": "Half Moon Pose",

        "mountain pose": "Mountain Pose",

        "tree pose": "Tree Pose",

        "warior1 pose": "Warrior I",

        "warior2 pose": "Warrior II",

        "warior3 pose": "Warrior III"
    };

    return names[name] || name;
}

// ---------------- UPDATE USER INTERFACE ----------------

function resetPrediction(message) {

    poseName.textContent = message;
    confidenceText.textContent = "0%";
    confidenceBar.style.width = "0%";
}

function showPrediction(result) {

    const percentage = result.confidence * 100;

    confidenceText.textContent =
        percentage.toFixed(1) + "%";

    confidenceBar.style.width =
        percentage + "%";

    if (result.confidence >= CONFIDENCE_THRESHOLD) {

        poseName.textContent =
            formatPoseName(result.label);

        statusEl.textContent = "Yoga pose detected";

    } else {

        poseName.textContent = "Uncertain pose";

        statusEl.textContent =
            "Try adjusting your pose or camera angle";
    }
}

// ---------------- START CAMERA ----------------

async function startCamera() {

    if (isRunning) return;

    startButton.disabled = true;
    stopButton.disabled = true;

    statusEl.textContent = "Loading AI model...";

    try {

        await loadYogaModel();
        await initializeMediaPipe();

        statusEl.textContent = "Starting camera...";

        stream = await navigator.mediaDevices.getUserMedia({

            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: "user"
            },

            audio: false
        });

        video.srcObject = stream;

        await video.play();

        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;

        canvas.style.aspectRatio =
            `${canvas.width} / ${canvas.height}`;

        placeholder.style.display = "none";

        canvas.style.display = "block";

        isRunning = true;

        lastVideoTime = -1;
        lastInferenceTime = 0;

        stopButton.disabled = false;

        statusEl.textContent =
            "Camera active - Show your full body";

        renderFrame();

    } catch (error) {

        console.error(error);

        stopCamera();

        statusEl.textContent =
            "Camera or AI error: " + error.message;
    }
}

// ---------------- REAL-TIME POSE DETECTION ----------------

function renderFrame() {

    if (!isRunning) return;

    try {

        const now = performance.now();

        if (
            video.readyState >= 2 &&
            video.currentTime !== lastVideoTime &&
            now - lastInferenceTime >= INFERENCE_INTERVAL
        ) {

            lastVideoTime = video.currentTime;
            lastInferenceTime = now;

            // Mirror the video like the original Python project.

            ctx.save();

            ctx.translate(canvas.width, 0);
            ctx.scale(-1, 1);

            ctx.drawImage(
                video,
                0,
                0,
                canvas.width,
                canvas.height
            );

            ctx.restore();

            // Detect 33 body landmarks.

            const results = landmarker.detectForVideo(
                canvas,
                now
            );

            if (
                results.landmarks &&
                results.landmarks.length > 0
            ) {

                const landmarks = results.landmarks[0];

                // Draw skeleton connections.

                drawingUtils.drawConnectors(
                    landmarks,
                    connections,
                    {
                        color: "#ffffff",
                        lineWidth: 2
                    }
                );

                // Draw green landmark points.

                drawingUtils.drawLandmarks(
                    landmarks,
                    {
                        color: "#4ade80",
                        fillColor: "#4ade80",
                        radius: 4,
                        lineWidth: 1
                    }
                );

                // Improved full-body visibility validation.

                if (isFullBodyVisible(landmarks)) {

                    const result = predictYogaPose(landmarks);

                    showPrediction(result);

                } else {

                    resetPrediction("Body detected");

                    statusEl.textContent =
                        "Adjust camera to show wrists and ankles";
                }

            } else {

                resetPrediction("No body detected");

                statusEl.textContent =
                    "Stand in front of the camera";
            }
        }

        animationId = requestAnimationFrame(renderFrame);

    } catch (error) {

        console.error(error);

        stopCamera();

        statusEl.textContent =
            "Detection error: " + error.message;
    }
}

// ---------------- STOP CAMERA ----------------

function stopCamera() {

    isRunning = false;

    if (animationId !== null) {

        cancelAnimationFrame(animationId);

        animationId = null;
    }

    if (stream) {

        stream.getTracks().forEach(
            track => track.stop()
        );

        stream = null;
    }

    video.pause();
    video.srcObject = null;

    if (landmarker) {

        landmarker.close();

        landmarker = null;
    }

    drawingUtils = null;
    connections = null;

    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    canvas.style.display = "none";

    placeholder.style.display = "";

    startButton.disabled = false;
    stopButton.disabled = true;

    lastVideoTime = -1;
    lastInferenceTime = 0;

    resetPrediction("Waiting...");

    statusEl.textContent = "Camera stopped";
}

// ---------------- BUTTON EVENTS ----------------

startButton.addEventListener("click", startCamera);

stopButton.addEventListener("click", stopCamera);

window.addEventListener("pagehide", stopCamera);

// ---------------- INITIAL STATE ----------------

startButton.disabled = false;

stopButton.disabled = true;

resetPrediction("Waiting...");

statusEl.textContent =
    "Ready - Click Start Camera";
