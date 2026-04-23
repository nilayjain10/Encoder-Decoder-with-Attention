document.addEventListener('DOMContentLoaded', () => {
    const sourceText = document.getElementById('sourceText');
    const targetText = document.getElementById('targetText');
    const translateBtn = document.getElementById('translateBtn');
    const charCount = document.getElementById('charCount');
    const copyBtn = document.getElementById('copyBtn');
    const modelBtns = document.querySelectorAll('.model-btn');
    const metricsDisplay = document.getElementById('metricsDisplay');
    const notification = document.getElementById('notification');

    let currentModel = 'best';

    // Character Count
    sourceText.addEventListener('input', () => {
        const length = sourceText.value.length;
        charCount.textContent = `${length} / 500`;
        
        if (length === 0) {
            targetText.innerHTML = '<p class="placeholder">Translation will appear here...</p>';
        }
    });

    // Model Selection
    modelBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            modelBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentModel = btn.dataset.model;
        });
    });

    // Translate Function
    const translate = async () => {
        const text = sourceText.value.trim();
        if (!text) return;

        translateBtn.classList.add('loading');
        translateBtn.disabled = true;

        try {
            const response = await fetch('/translate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, model_type: currentModel })
            });

            const data = await response.json();
            
            if (response.ok) {
                targetText.textContent = data.translation || "(No translation)";
            } else {
                targetText.innerHTML = `<p style="color: #f43f5e">Error: ${data.detail || 'Translation failed'}</p>`;
            }
        } catch (error) {
            targetText.innerHTML = `<p style="color: #f43f5e">Error: Network or server error</p>`;
        } finally {
            translateBtn.classList.remove('loading');
            translateBtn.disabled = false;
        }
    };

    translateBtn.addEventListener('click', translate);

    // Copy to Clipboard
    copyBtn.addEventListener('click', () => {
        const text = targetText.textContent;
        if (text && !text.includes('Translation will appear here')) {
            navigator.clipboard.writeText(text).then(() => {
                notification.classList.add('show');
                setTimeout(() => notification.classList.remove('show'), 2000);
            });
        }
    });

    // Fetch Metrics
    const fetchMetrics = async () => {
        try {
            const response = await fetch('/metrics');
            const data = await response.json();
            
            if (response.ok && data.lstm) {
                metricsDisplay.innerHTML = `
                    <div class="metric-item">
                        <div class="metric-value">${data.lstm.bleu_score.toFixed(4)}</div>
                        <div class="metric-label">BLEU Score</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">${data.lstm.final_train_loss.toFixed(4)}</div>
                        <div class="metric-label">Training Loss</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">${data.lstm.final_val_loss.toFixed(4)}</div>
                        <div class="metric-label">Validation Loss</div>
                    </div>
                `;
            }
        } catch (error) {
            console.error('Failed to fetch metrics', error);
        }
    };

    fetchMetrics();
});
