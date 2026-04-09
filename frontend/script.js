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

// --- Speech to Text (Web Speech API) ---
const micBtn = document.getElementById('mic-btn');
let recognition;
let isRecording = false;

if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    recognition = new SpeechRecognition();
    recognition.lang = 'te-IN'; // Telugu
    recognition.continuous = false;
    recognition.interimResults = false;

    recognition.onstart = function() {
        isRecording = true;
        input.value = ''; // Clear input on new dictation
        micBtn.classList.add('recording');
        micBtn.querySelector('.btn-text').textContent = '🛑 Recording...';
    };

    recognition.onresult = function(event) {
        let finalTranscript = '';
        for (let i = event.resultIndex; i < event.results.length; ++i) {
            if (event.results[i].isFinal) {
                finalTranscript += event.results[i][0].transcript;
            }
        }
        if (finalTranscript) {
            // Replace instead of append per user request
            input.value = finalTranscript;
        }
    };

    recognition.onerror = function(event) {
        console.error('Speech recognition error', event.error);
        stopRecording();
        alert('Microphone error: ' + event.error);
    };

    recognition.onend = function() {
        stopRecording();
    };
    
} else {
    micBtn.style.display = 'none';
    console.warn("Speech API not supported in this browser.");
}

function stopRecording() {
    isRecording = false;
    micBtn.classList.remove('recording');
    micBtn.querySelector('.btn-text').textContent = '🎙️ Dictate';
}

micBtn.addEventListener('click', () => {
    if (!recognition) return;
    
    if (isRecording) {
        recognition.stop();
    } else {
        recognition.start();
    }
});

// --- Audio File Upload for Backend Transcription ---
const audioUpload = document.getElementById('audio-upload');
const uploadLabel = document.getElementById('upload-label');
const uploadSpinner = document.getElementById('upload-spinner');

audioUpload.addEventListener('change', async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const validExtensions = ['.wav', '.aiff', '.flac'];
    const isValid = validExtensions.some(ext => file.name.toLowerCase().endsWith(ext));
    
    if (!isValid) {
        alert('Please upload a valid .wav, .flac, or .aiff file.');
        audioUpload.value = ''; // Reset
        return;
    }

    // UI Loading state
    input.value = ''; // Clear input on new file upload
    uploadLabel.classList.add('recording');
    uploadLabel.querySelector('.btn-text').textContent = 'Transcribing...';
    uploadSpinner.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('http://localhost:8000/transcribe', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.detail || `Server error: ${response.status}`);
        }

        if (data.transcription) {
            input.value = data.transcription; // Automatically replaces previous text
        } else if (data.error) {
            alert(data.error);
        }

    } catch (err) {
        console.error(err);
        alert('Failed to transcribe audio. Error: ' + err.message);
    } finally {
        // Reset UI
        uploadLabel.classList.remove('recording');
        uploadLabel.querySelector('.btn-text').textContent = '📁 Upload Audio (.wav)';
        uploadSpinner.classList.add('hidden');
        audioUpload.value = ''; // Reset input to allow re-uploading the same file
    }
});

// --- Routing to Translate Page ---
const goTranslateBtn = document.getElementById('go-translate-btn');
if (goTranslateBtn) {
    goTranslateBtn.addEventListener('click', () => {
        const text = input.value.trim();
        if (text) {
            sessionStorage.setItem('teluguData', text);
        }
        window.location.href = 'translate.html';
    });
}
