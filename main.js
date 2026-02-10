// Main JavaScript functionality for Fake Job Detection System

document.addEventListener('DOMContentLoaded', function() {
    // Smooth scrolling for anchor links
    const anchorLinks = document.querySelectorAll('a[href^="#"]');
    anchorLinks.forEach(link => {
        link.addEventListener('click', function(e) {
            e.preventDefault();
            const targetId = this.getAttribute('href');
            const targetElement = document.querySelector(targetId);
            if (targetElement) {
                targetElement.scrollIntoView({
                    behavior: 'smooth'
                });
            }
        });
    });

    // Auto-hide toast messages
    const toast = document.querySelector('.toast');
    if (toast) {
        setTimeout(() => {
            toast.style.opacity = '0';
            setTimeout(() => toast.remove(), 300);
        }, 4000);
    }

    // Form validation and enhancement
    const jobForm = document.querySelector('.job-form');
    if (jobForm) {
        jobForm.addEventListener('submit', function(e) {
            const requiredFields = jobForm.querySelectorAll('[required]');
            let isValid = true;
            
            requiredFields.forEach(field => {
                if (!field.value.trim()) {
                    field.style.borderColor = '#ff6b6b';
                    isValid = false;
                } else {
                    field.style.borderColor = '';
                }
            });
            
            if (!isValid) {
                e.preventDefault();
                alert('Please fill in all required fields (marked with *)');
            }
        });

        // Real-time validation
        const inputs = jobForm.querySelectorAll('input, textarea');
        inputs.forEach(input => {
            input.addEventListener('blur', function() {
                if (this.hasAttribute('required') && !this.value.trim()) {
                    this.style.borderColor = '#ff6b6b';
                } else {
                    this.style.borderColor = '';
                }
            });
        });
    }

    // Auto-resize textareas
    const textareas = document.querySelectorAll('textarea');
    textareas.forEach(textarea => {
        textarea.addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = this.scrollHeight + 'px';
        });
    });

    // Add loading state to submit button
    const submitBtn = document.querySelector('.submit');
    if (submitBtn) {
        submitBtn.addEventListener('click', function() {
            this.innerHTML = '🔄 Analyzing...';
            this.disabled = true;
        });
    }

    // Copy to clipboard functionality
    const copyBtns = document.querySelectorAll('.copy-btn');
    copyBtns.forEach(btn => {
        btn.addEventListener('click', function() {
            const textToCopy = this.dataset.copy;
            navigator.clipboard.writeText(textToCopy).then(() => {
                const originalText = this.innerHTML;
                this.innerHTML = '✓ Copied!';
                setTimeout(() => {
                    this.innerHTML = originalText;
                }, 2000);
            });
        });
    });

    // Print functionality enhancement
    window.addEventListener('beforeprint', function() {
        document.body.classList.add('printing');
    });
    
    window.addEventListener('afterprint', function() {
        document.body.classList.remove('printing');
    });
});

// API functions for real-time analysis
async function analyzeText(text) {
    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text: text })
        });
        
        if (response.ok) {
            return await response.json();
        } else {
            throw new Error('Analysis failed');
        }
    } catch (error) {
        console.error('Error analyzing text:', error);
        return null;
    }
}

// Real-time analysis for text input
function setupRealTimeAnalysis() {
    const textInputs = document.querySelectorAll('textarea[name="description"], textarea[name="company_profile"]');
    
    textInputs.forEach(input => {
        let timeout;
        input.addEventListener('input', function() {
            clearTimeout(timeout);
            timeout = setTimeout(async () => {
                if (this.value.trim().length > 50) {
                    const analysis = await analyzeText(this.value);
                    if (analysis) {
                        showAnalysisPreview(this, analysis);
                    }
                } else {
                    hideAnalysisPreview(this);
                }
            }, 1000);
        });
    });
}

function showAnalysisPreview(element, analysis) {
    let preview = element.parentNode.querySelector('.analysis-preview');
    if (!preview) {
        preview = document.createElement('div');
        preview.className = 'analysis-preview';
        element.parentNode.appendChild(preview);
    }
    
    const riskColor = analysis.risk_level === 'high' ? '#ff6b6b' : 
                     analysis.risk_level === 'medium' ? '#ffa726' : '#4caf50';
    
    preview.innerHTML = `
        <div style="margin-top: 10px; padding: 10px; background: rgba(255,255,255,0.05); border-radius: 8px; border-left: 4px solid ${riskColor};">
            <small style="color: ${riskColor}; font-weight: 600;">
                Risk Level: ${analysis.risk_level.toUpperCase()} (${analysis.risk_score}%)
            </small>
            ${analysis.analysis.red_flags.length > 0 ? 
                `<br><small style="color: #ff6b6b;">Red flags: ${analysis.analysis.red_flags.join(', ')}</small>` : ''}
        </div>
    `;
}

function hideAnalysisPreview(element) {
    const preview = element.parentNode.querySelector('.analysis-preview');
    if (preview) {
        preview.remove();
    }
}

// Initialize real-time analysis if on the main page
if (window.location.pathname === '/') {
    document.addEventListener('DOMContentLoaded', setupRealTimeAnalysis);
}