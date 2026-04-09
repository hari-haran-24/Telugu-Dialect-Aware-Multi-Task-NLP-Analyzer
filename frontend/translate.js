document.addEventListener('DOMContentLoaded', () => {
    const sourceText = document.getElementById('source-text');
    const translatedText = document.getElementById('translated-text');
    const targetDialect = document.getElementById('target-dialect');
    const backBtn = document.getElementById('back-btn');
    const copyBtn = document.getElementById('copy-btn');
    const loadingOverlay = document.getElementById('loading-overlay');

    // 1. Receive text from Home Page
    const storedData = sessionStorage.getItem('teluguData');
    if (storedData) {
        sourceText.value = storedData;
    } else {
        sourceText.value = "మేము మార్కెట్ కి పోవుతాండ్లము, సాయంత్రం వస్తాము."; // Optional fallback sample
    }

    const sourceDialectLabel = document.getElementById('source-dialect-label');
    const allDialects = ["Telangana", "Coastal Andhra", "Rayalaseema"];
    let currentSourceDialect = "";

    async function analyzeSourceDialect() {
        const text = sourceText.value.trim();
        if (!text) {
            sourceDialectLabel.innerText = "No source text";
            return;
        }

        try {
            sourceDialectLabel.innerText = "Analyzing Source Dialect...";
            const response = await fetch('http://localhost:8000/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: text })
            });

            if (!response.ok) throw new Error();
            const data = await response.json();
            
            // Standardize output name
            currentSourceDialect = data.dialect === 'Coastal' ? 'Coastal Andhra' : data.dialect; 

            sourceDialectLabel.innerText = `Source Dialect: ${currentSourceDialect} Telugu`;
            updateTargetDropdown();

        } catch (err) {
            console.error("Failed to analyze source dialect:", err);
            sourceDialectLabel.innerText = "Source Dialect: Unknown";
        }
    }

    function updateTargetDropdown() {
        targetDialect.innerHTML = '<option value="" disabled selected>Select Dialect</option>';
        allDialects.forEach(d => {
            if (d !== currentSourceDialect) {
                const opt = document.createElement('option');
                opt.value = d;
                opt.textContent = `${d} Telugu`;
                targetDialect.appendChild(opt);
            }
        });
    }

    // Run automatically
    analyzeSourceDialect();

    // 2. Navigation
    backBtn.addEventListener('click', () => {
        window.location.href = 'index.html';
    });

    // 3. Trigger translation implicitly on dropdown change
    targetDialect.addEventListener('change', async (e) => {
        const text = sourceText.value.trim();
        const dialect = e.target.value;
        
        if (!text) {
            alert("No source text available to translate. Go back and enter text.");
            return;
        }
        if (!dialect) return;

        // UI Feedback & Spinner
        loadingOverlay.classList.remove('hidden');
        copyBtn.classList.add('hidden');

        try {
            const response = await fetch('http://localhost:8000/translate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    text: text,
                    target_dialect: dialect
                })
            });

            const data = await response.json();
            
            if (!response.ok) {
                throw new Error(data.detail || `Server error: ${response.status}`);
            }

            if (data.translated_text) {
                translatedText.value = data.translated_text;
                // Reveal the highly requested Copy button
                copyBtn.classList.remove('hidden'); 
            }

        } catch (err) {
            console.error(err);
            translatedText.value = "Translation failed.";
            alert('Failed to translate dialect. Ensure backend is running. Error: ' + err.message);
        } finally {
            // Remove overlay instantly
            loadingOverlay.classList.add('hidden');
        }
    });

    // 4. Copy functionality implementation
    copyBtn.addEventListener('click', async () => {
        const textToCopy = translatedText.value;
        if (!textToCopy) return;

        try {
            await navigator.clipboard.writeText(textToCopy);
            const originalText = copyBtn.innerText;
            
            // Visual feedback loop
            copyBtn.innerText = "✓ Copied!";
            copyBtn.style.background = "#10b981"; // Var --safe-color loosely injected
            
            setTimeout(() => {
                copyBtn.innerText = originalText;
                copyBtn.style.background = "var(--accent-primary)";
            }, 2000);
        } catch (err) {
            alert('Navigation clipboard API failed. Select all and copy manually.');
        }
    });
});
