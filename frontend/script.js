const btn = document.getElementById('analyze-btn');
const input = document.getElementById('telugu-input');
const resultsSection = document.getElementById('results-section');
const spinner = btn.querySelector('.spinner');

// Elements
const elDialect = document.getElementById('res-dialect');
const elTopic = document.getElementById('res-topic');
const elToxicity = document.getElementById('res-toxicity');
const elToxicityCard = document.getElementById('card-toxicity');
const elNerList = document.getElementById('res-ner');

function setInput(text) {
    input.value = text;
    // Optionally trigger analysis automatically
    // analyzeText();
}

async function analyzeText() {
    const text = input.value.trim();
    if (!text) {
        alert('Please enter some Telugu text!');
        return;
    }

    // UI Loading state
    btn.disabled = true;
    spinner.classList.remove('hidden');
    resultsSection.classList.add('hidden');

    try {
        const response = await fetch('http://localhost:8000/analyze', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text })
        });

        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }

        const data = await response.json();
        
        // Populate Data
        elDialect.textContent = data.dialect;
        elTopic.textContent = data.topic;
        
        // Toxicity logic
        elToxicity.textContent = data.toxicity.label;
        if (data.toxicity.label === 'Offensive') {
            elToxicity.className = 'res-value danger-text';
            elToxicityCard.style.borderColor = 'rgba(239, 68, 68, 0.5)';
            elToxicityCard.style.background = 'rgba(239, 68, 68, 0.05)';
        } else {
            elToxicity.className = 'res-value safe-text';
            elToxicityCard.style.borderColor = 'rgba(16, 185, 129, 0.5)';
            elToxicityCard.style.background = 'rgba(16, 185, 129, 0.05)';
        }

        // NER logic
        elNerList.innerHTML = '';
        if (data.entities && data.entities.length > 0) {
            data.entities.forEach(ent => {
                const li = document.createElement('li');
                li.className = 'ner-item';
                li.textContent = `${ent.word} (${ent.entity})`;
                elNerList.appendChild(li);
            });
        } else {
            const li = document.createElement('li');
            li.style.color = 'var(--text-muted)';
            li.textContent = 'No entities found';
            elNerList.appendChild(li);
        }

        // Show results
        resultsSection.classList.remove('hidden');

    } catch (err) {
        console.error(err);
        alert('Failed to connect to the backend. Ensure FastAPI server is running on localhost:8000.');
    } finally {
        // Reset UI
        btn.disabled = false;
        spinner.classList.add('hidden');
    }
}

btn.addEventListener('click', analyzeText);
