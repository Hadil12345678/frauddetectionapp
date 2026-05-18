async function predict() {

    const amountInput = document.getElementById("amount").value;
    const resultDiv = document.getElementById("result");

    // ✅ 1. Validate input
    if (!amountInput || isNaN(amountInput)) {
        resultDiv.innerHTML = "❌ Please enter a valid amount";
        resultDiv.style.color = "orange";
        return;
    }

    // ✅ 2. Create 30 features (same order as training)
    let features = new Array(30).fill(0);
    features[29] = parseFloat(amountInput); // Amount

    try {
        // ✅ 3. Show loading
        resultDiv.innerHTML = "⏳ Predicting...";
        resultDiv.style.color = "white";

        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                features: features
            })
        });

        // ✅ 4. Check response
        if (!response.ok) {
            throw new Error("Server error");
        }

        const data = await response.json();

        // ✅ 5. Display result
        if (data.fraud) {
            resultDiv.innerHTML =
                `⚠️ FRAUD DETECTED <br> Probability: ${data.probability.toFixed(4)}`;
            resultDiv.style.color = "red";
        } else {
            resultDiv.innerHTML =
                `✅ SAFE TRANSACTION <br> Probability: ${data.probability.toFixed(4)}`;
            resultDiv.style.color = "lightgreen";
        }

    } catch (error) {
        // ❌ 6. Handle errors
        resultDiv.innerHTML = "❌ Backend not running or error occurred";
        resultDiv.style.color = "orange";
        console.error(error);
    }
}