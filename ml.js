// ============================================
// EcoCampus - CART Decision Tree Classifier
// ============================================

// Demonstration training dataset.
// These are illustrative, synthetic examples.
// Replace them with labelled campus records
// when real historical data becomes available.

const trainingData = [
    { energy: 100, water: 500, waste: 20, label: "Low" },
    { energy: 150, water: 700, waste: 25, label: "Low" },
    { energy: 180, water: 800, waste: 30, label: "Low" },
    { energy: 200, water: 900, waste: 35, label: "Low" },
    { energy: 250, water: 1000, waste: 40, label: "Low" },
    { energy: 300, water: 1100, waste: 45, label: "Low" },

    { energy: 350, water: 1200, waste: 50, label: "Normal" },
    { energy: 400, water: 1500, waste: 60, label: "Normal" },
    { energy: 450, water: 1600, waste: 70, label: "Normal" },
    { energy: 500, water: 1800, waste: 80, label: "Normal" },
    { energy: 550, water: 2000, waste: 90, label: "Normal" },
    { energy: 600, water: 2200, waste: 100, label: "Normal" },

    { energy: 700, water: 2500, waste: 120, label: "High" },
    { energy: 800, water: 2800, waste: 140, label: "High" },
    { energy: 900, water: 3000, waste: 160, label: "High" },
    { energy: 1000, water: 3500, waste: 180, label: "High" },
    { energy: 1200, water: 4000, waste: 220, label: "High" },
    { energy: 1500, water: 5000, waste: 300, label: "High" }
];

const FEATURES = ["energy", "water", "waste"];

// Calculate Gini impurity
function calculateGini(records) {

    if (records.length === 0) return 0;

    const counts = {};

    records.forEach(record => {
        counts[record.label] =
            (counts[record.label] || 0) + 1;
    });

    let impurity = 1;

    Object.values(counts).forEach(count => {
        const probability = count / records.length;
        impurity -= probability * probability;
    });

    return impurity;
}

// Find majority class
function majorityClass(records) {

    const counts = {};

    records.forEach(record => {
        counts[record.label] =
            (counts[record.label] || 0) + 1;
    });

    return Object.keys(counts).sort(
        (a, b) => counts[b] - counts[a]
    )[0];
}

// Find the best CART split
function findBestSplit(records) {

    let bestSplit = null;
    let bestGini = Infinity;

    FEATURES.forEach(feature => {

        const values = [...new Set(
            records.map(record => record[feature])
        )].sort((a, b) => a - b);

        for (let i = 0; i < values.length - 1; i++) {

            const threshold =
                (values[i] + values[i + 1]) / 2;

            const left = records.filter(
                record => record[feature] <= threshold
            );

            const right = records.filter(
                record => record[feature] > threshold
            );

            if (left.length === 0 || right.length === 0) {
                continue;
            }

            const weightedGini =
                (left.length / records.length) *
                calculateGini(left) +
                (right.length / records.length) *
                calculateGini(right);

            if (weightedGini < bestGini) {

                bestGini = weightedGini;

                bestSplit = {
                    feature,
                    threshold,
                    left,
                    right
                };
            }
        }
    });

    return bestSplit;
}

// Recursively build the Decision Tree
function buildTree(records, depth = 0) {

    const prediction = majorityClass(records);

    if (
        depth >= 4 ||
        records.length < 2 ||
        calculateGini(records) === 0
    ) {
        return { type: "leaf", prediction };
    }

    const split = findBestSplit(records);

    if (!split) {
        return { type: "leaf", prediction };
    }

    return {
        type: "node",
        feature: split.feature,
        threshold: split.threshold,

        left: buildTree(split.left, depth + 1),
        right: buildTree(split.right, depth + 1)
    };
}

// Train the Decision Tree
const decisionTree = buildTree(trainingData);

// Predict consumption category
function predictConsumption(input) {

    let node = decisionTree;
    const path = [];

    while (node.type === "node") {

        const value = Number(input[node.feature]);

        if (!Number.isFinite(value) || value < 0) {
            throw new Error("Invalid consumption input.");
        }

        const direction =
            value <= node.threshold ? "left" : "right";

        path.push(
            node.feature + " " +
            (direction === "left" ? "<=" : ">") +
            " " + node.threshold.toFixed(2)
        );

        node = node[direction];
    }

    return {
        prediction: node.prediction,
        decisionPath: path
    };
}

// Expose the trained model to index.html
window.EcoCampusML = {
    predict: predictConsumption,
    trainingSize: trainingData.length,
    algorithm: "CART Decision Tree"
};

console.log("EcoCampus Decision Tree trained successfully.");
