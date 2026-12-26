const form = document.getElementById("ingreds-form")
const box = document.getElementById("box")
const res = document.getElementById("result")

form.addEventListener("submit", async(event)=>{
    event.preventDefault();
    const txt = box.value.trim();

    if(!txt){
        res.textContent = "Enter ingredients!";
        return;
    }

    res.textContent = "Scanning...";

    try{
        const response = await fetch("/predict",{
            method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ingredients_text : txt})
        });

        const data = await response.json();
        if(!response.ok){
            res.textContent = "Failed to predict! Try again!";
            return;
        }
        
        const toxicity = (data.proba * 100).toFixed(2);
        res.innerHTML= `
        <strong>Risk: ${toxicity}%</strong><br/>
        `;
    } 
    catch(err){
        res.textContent = "Server error!";
    }
});

//<strong>Comment: ${data.label}</strong>