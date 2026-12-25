/**
 * DocuMind RAG — Frontend Application Logic
 * Single Page Application for Document Q&A with Citation Grounding
 */

document.addEventListener('DOMContentLoaded', () => {
  // ── State ────────────────────────────────────────────────────────────────
  const state = {
    connected: false,
    googleConfigured: false,
    groqConfigured: false,
    activeLlm: 'none',
    files: [],
    messages: [],
    isUploading: false,
    isGenerating: false,
  };

  // Auto-detect API base: if accessed from file:// or a different port (e.g. Live Server), point to localhost:8000
  const API_BASE = (window.location.protocol === 'file:' || (window.location.port !== '8000' && window.location.port !== '8001'))
    ? 'http://localhost:8000'
    : '';

  // ── DOM References ───────────────────────────────────────────────────────
  const els = {
    // Header
    statusBackendPill: document.getElementById('status-backend-pill'),
    statusBackendText: document.getElementById('status-backend-text'),
    statusLlmPill: document.getElementById('status-llm-pill'),
    statusLlmText: document.getElementById('status-llm-text'),
    btnOpenSettings: document.getElementById('btn-open-settings'),

    // Sidebar
    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('file-input'),
    dropzoneProgress: document.getElementById('dropzone-progress'),
    uploadStatusText: document.getElementById('upload-status-text'),
    uploadProgressFill: document.getElementById('upload-progress-fill'),
    docCountBadge: document.getElementById('doc-count-badge'),
    btnRefreshFiles: document.getElementById('btn-refresh-files'),
    fileListContainer: document.getElementById('file-list-container'),
    fileListEmpty: document.getElementById('file-list-empty'),
    btnClearAllDocs: document.getElementById('btn-clear-all-docs'),

    // Meta
    metaStorage: document.getElementById('meta-storage'),
    metaEmbeddings: document.getElementById('meta-embeddings'),
    metaTopk: document.getElementById('meta-topk'),

    // Chat
    activeDocsIndicator: document.getElementById('active-docs-indicator'),
    btnClearChat: document.getElementById('btn-clear-chat'),
    messagesContainer: document.getElementById('messages-container'),
    chatWelcomeHero: document.getElementById('chat-welcome-hero'),
    chatStream: document.getElementById('chat-stream'),
    thinkingIndicator: document.getElementById('thinking-indicator'),
    thinkingText: document.getElementById('thinking-text'),
    chatBanner: document.getElementById('chat-banner'),
    chatBannerText: document.getElementById('chat-banner-text'),
    btnBannerAction: document.getElementById('btn-banner-action'),
    chatForm: document.getElementById('chat-form'),
    chatInput: document.getElementById('chat-input'),
    btnSendMessage: document.getElementById('btn-send-message'),

    // Settings Modal
    settingsModal: document.getElementById('settings-modal'),
    btnCloseSettings: document.getElementById('btn-close-settings'),
    btnCancelSettings: document.getElementById('btn-cancel-settings'),
    btnSaveKeys: document.getElementById('btn-save-keys'),
    saveBtnText: document.getElementById('save-btn-text'),
    saveBtnSpinner: document.getElementById('save-btn-spinner'),
    inputGoogleKey: document.getElementById('input-google-key'),
    inputGroqKey: document.getElementById('input-groq-key'),
    settingsStatusBox: document.getElementById('settings-status-box'),

    // Toast Container
    toastContainer: document.getElementById('toast-container'),
  };

  // ── Initialization ───────────────────────────────────────────────────────
  init();

  async function init() {
    setupEventListeners();
    await checkStatus();
    await loadFiles();
    setupTextareaAutoResize();

    // Periodic light status poll every 20s
    setInterval(checkStatus, 20000);
  }

  // ── Event Listeners ──────────────────────────────────────────────────────
  function setupEventListeners() {
    // Dropzone
    els.dropzone.addEventListener('click', (e) => {
      if (state.isUploading) return;
      els.fileInput.click();
    });

    els.fileInput.addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (file) handleFileUpload(file);
      els.fileInput.value = '';
    });

    ['dragenter', 'dragover'].forEach(name => {
      els.dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.dropzone.classList.add('drag-over');
      });
    });

    ['dragleave', 'drop'].forEach(name => {
      els.dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.dropzone.classList.remove('drag-over');
      });
    });

    els.dropzone.addEventListener('drop', (e) => {
      const dt = e.dataTransfer;
      const file = dt.files[0];
      if (file) handleFileUpload(file);
    });

    // Refresh & Clear files
    els.btnRefreshFiles.addEventListener('click', () => {
      loadFiles();
      checkStatus();
      showToast('Document list refreshed', 'info');
    });

    els.btnClearAllDocs.addEventListener('click', () => {
      if (confirm('Are you sure you want to remove all indexed documents from the vector database?')) {
        clearAllDocuments();
      }
    });

    // Chat submit & textarea
    els.chatForm.addEventListener('submit', (e) => {
      e.preventDefault();
      handleChatSubmit();
    });

    els.chatInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleChatSubmit();
      }
    });

    els.btnClearChat.addEventListener('click', () => {
      state.messages = [];
      renderMessages();
      showToast('Chat history cleared', 'info');
    });

    // Quick Prompt Chips
    document.querySelectorAll('.chip-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const query = btn.dataset.query;
        if (query) {
          els.chatInput.value = query;
          handleChatSubmit();
        }
      });
    });

    // Settings Modal
    els.btnOpenSettings.addEventListener('click', () => openSettingsModal());
    els.btnCloseSettings.addEventListener('click', () => closeSettingsModal());
    els.btnCancelSettings.addEventListener('click', () => closeSettingsModal());
    els.btnSaveKeys.addEventListener('click', () => saveApiKeys());

    els.btnBannerAction.addEventListener('click', () => {
      openSettingsModal();
    });

    // Password visibility toggles
    document.querySelectorAll('.btn-toggle-pwd').forEach(btn => {
      btn.addEventListener('click', () => {
        const targetId = btn.dataset.target;
        const input = document.getElementById(targetId);
        if (input) {
          input.type = input.type === 'password' ? 'text' : 'password';
          btn.textContent = input.type === 'password' ? '👁️' : '🙈';
        }
      });
    });

    // Close modal on Escape or background click
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !els.settingsModal.classList.contains('hidden')) {
        closeSettingsModal();
      }
    });

    els.settingsModal.addEventListener('click', (e) => {
      if (e.target === els.settingsModal) {
        closeSettingsModal();
      }
    });
  }

  // ── Auto-resize Textarea ─────────────────────────────────────────────────
  function setupTextareaAutoResize() {
    els.chatInput.addEventListener('input', () => {
      els.chatInput.style.height = 'auto';
      const newHeight = Math.min(els.chatInput.scrollHeight, 140);
      els.chatInput.style.height = `${newHeight}px`;
    });
  }

  // ── API Status Check ─────────────────────────────────────────────────────
  async function checkStatus() {
    try {
      const res = await fetch(`${API_BASE}/api/status`);
      if (res.ok) {
        const data = await res.json();
        state.connected = true;
        state.googleConfigured = data.google_api_key_configured;
        state.groqConfigured = data.groq_api_key_configured;

        // Update pills
        els.statusBackendPill.className = 'status-pill status-online';
        els.statusBackendText.textContent = 'API Connected';

        if (state.googleConfigured) {
          els.statusLlmPill.className = 'status-pill provider-pill';
          els.statusLlmText.textContent = data.llm_model ? `Gemini (${data.llm_model})` : 'Gemini Active';
        } else if (state.groqConfigured) {
          els.statusLlmPill.className = 'status-pill provider-pill';
          els.statusLlmText.textContent = data.groq_model ? `Groq (${data.groq_model})` : 'Groq Active';
        } else {
          els.statusLlmPill.className = 'status-pill status-offline';
          els.statusLlmText.textContent = 'No LLM Key Set';
        }

        // Meta tags
        if (els.metaStorage) els.metaStorage.textContent = `Qdrant (${data.storage || 'In-Memory'})`;
        if (els.metaEmbeddings) els.metaEmbeddings.textContent = data.embedding_model || 'text-embedding-004';
        if (els.metaTopk) els.metaTopk.textContent = `Top ${data.top_k || 4} Chunks`;

        updateBannerState();
      } else {
        markApiOffline();
      }
    } catch (e) {
      markApiOffline();
    }
  }

  function markApiOffline() {
    state.connected = false;
    els.statusBackendPill.className = 'status-pill status-offline';
    els.statusBackendText.textContent = 'API Offline';
    els.statusLlmPill.className = 'status-pill status-offline';
    els.statusLlmText.textContent = 'Disconnected';
    updateBannerState();
  }

  function updateBannerState() {
    if (!state.connected) {
      showBanner('Cannot reach backend. Make sure FastAPI server is running on port 8000.', 'Retry', () => checkStatus());
    } else if (!state.googleConfigured && !state.groqConfigured) {
      showBanner('No LLM API key configured. Configure your Google Gemini or Groq key to get started.', 'Configure Keys', () => openSettingsModal());
    } else if (state.files.length === 0) {
      showBanner('No documents indexed yet. Upload a PDF using the sidebar to ask questions.', 'Upload PDF', () => els.fileInput.click());
    } else {
      els.chatBanner.classList.add('hidden');
    }
  }

  function showBanner(text, actionText, actionFn) {
    els.chatBannerText.textContent = text;
    els.btnBannerAction.textContent = actionText;
    els.btnBannerAction.onclick = actionFn;
    els.chatBanner.classList.remove('hidden');
  }

  // ── Document Operations ──────────────────────────────────────────────────
  async function loadFiles() {
    try {
      const res = await fetch(`${API_BASE}/files`);
      if (res.ok) {
        const data = await res.json();
        state.files = data.files || [];
        renderFileList();
      }
    } catch (e) {
      console.warn('Could not load files:', e);
    }
  }

  function renderFileList() {
    const count = state.files.length;
    els.docCountBadge.textContent = count;
    els.activeDocsIndicator.textContent = `${count} file${count === 1 ? '' : 's'} in scope`;
    els.btnClearAllDocs.disabled = count === 0;

    // Clear list
    els.fileListContainer.innerHTML = '';

    if (count === 0) {
      els.fileListContainer.appendChild(els.fileListEmpty);
      return;
    }

    state.files.forEach(filename => {
      const card = document.createElement('div');
      card.className = 'doc-item-card';

      card.innerHTML = `
        <div class="doc-card-left">
          <div class="doc-card-icon">📄</div>
          <div class="doc-card-details">
            <div class="doc-card-name" title="${escapeHtml(filename)}">${escapeHtml(filename)}</div>
            <div class="doc-card-meta">Ready for retrieval</div>
          </div>
        </div>
        <button class="btn-doc-delete" title="Remove ${escapeHtml(filename)}">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="3 6 5 6 21 6"></polyline>
            <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
          </svg>
        </button>
      `;

      // Delete listener
      const deleteBtn = card.querySelector('.btn-doc-delete');
      deleteBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        deleteDocument(filename);
      });

      els.fileListContainer.appendChild(card);
    });

    updateBannerState();
  }

  async function handleFileUpload(file) {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      showToast('Only PDF documents are supported.', 'error');
      return;
    }

    if (!state.googleConfigured) {
      showToast('GOOGLE_API_KEY required for document embeddings. Please configure keys first.', 'error');
      openSettingsModal();
      return;
    }

    state.isUploading = true;
    els.dropzoneProgress.classList.remove('hidden');
    els.uploadStatusText.textContent = `Parsing & chunking "${file.name}"...`;

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData,
      });

      const data = await res.json();

      if (res.ok) {
        showToast(`Indexed ${data.chunks_indexed} chunks from ${data.pages} pages!`, 'success');
        await loadFiles();
        checkStatus();
      } else {
        showToast(data.detail || 'Upload failed. Check server logs.', 'error');
      }
    } catch (err) {
      showToast(`Network error: ${err.message}`, 'error');
    } finally {
      state.isUploading = false;
      els.dropzoneProgress.classList.add('hidden');
    }
  }

  async function deleteDocument(filename) {
    try {
      const res = await fetch(`${API_BASE}/files/${encodeURIComponent(filename)}`, {
        method: 'DELETE',
      });
      if (res.ok) {
        showToast(`Removed "${filename}"`, 'info');
        await loadFiles();
      } else {
        const data = await res.json();
        showToast(data.detail || 'Failed to remove document', 'error');
      }
    } catch (e) {
      showToast('Network error while deleting', 'error');
    }
  }

  async function clearAllDocuments() {
    try {
      const res = await fetch(`${API_BASE}/files`, { method: 'DELETE' });
      if (res.ok) {
        showToast('All documents removed from vector database', 'info');
        await loadFiles();
      } else {
        showToast('Failed to clear documents', 'error');
      }
    } catch (e) {
      showToast('Network error', 'error');
    }
  }

  // ── Chat Submission & Rendering ──────────────────────────────────────────
  async function handleChatSubmit() {
    const question = els.chatInput.value.trim();
    if (!question || state.isGenerating) return;

    if (state.files.length === 0) {
      showToast('Please upload a PDF document before asking questions.', 'error');
      return;
    }

    // Add user message to state
    const userMsg = {
      role: 'user',
      content: question,
      timestamp: new Date(),
    };
    state.messages.push(userMsg);

    // Clear input
    els.chatInput.value = '';
    els.chatInput.style.height = 'auto';

    renderMessages();

    // Start Generation
    state.isGenerating = true;
    els.btnSendMessage.disabled = true;
    els.thinkingIndicator.classList.remove('hidden');
    scrollToBottom();

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      });

      const data = await res.json();

      if (res.ok) {
        state.messages.push({
          role: 'assistant',
          content: data.answer,
          sources: data.sources || [],
          llmProvider: data.llm_provider || 'unknown',
          timestamp: new Date(),
        });
      } else {
        state.messages.push({
          role: 'assistant',
          content: `⚠️ **Error:** ${data.detail || 'Failed to generate answer. Check API keys in Settings.'}`,
          sources: [],
          llmProvider: 'error',
          timestamp: new Date(),
        });
      }
    } catch (err) {
      state.messages.push({
        role: 'assistant',
        content: `⚠️ **Network Error:** Could not contact backend: ${err.message}`,
        sources: [],
        llmProvider: 'error',
        timestamp: new Date(),
      });
    } finally {
      state.isGenerating = false;
      els.btnSendMessage.disabled = false;
      els.thinkingIndicator.classList.add('hidden');
      renderMessages();
      scrollToBottom();
      els.chatInput.focus();
    }
  }

  function renderMessages() {
    if (state.messages.length === 0) {
      els.chatWelcomeHero.classList.remove('hidden');
      els.chatStream.innerHTML = '';
      return;
    }

    els.chatWelcomeHero.classList.add('hidden');
    els.chatStream.innerHTML = '';

    state.messages.forEach((msg, idx) => {
      const row = document.createElement('div');
      row.className = `message-row ${msg.role === 'user' ? 'user-row' : 'assistant-row'}`;

      if (msg.role === 'user') {
        row.innerHTML = `
          <div class="avatar user-avatar">U</div>
          <div class="message-bubble-wrap">
            <div class="message-bubble user-bubble">
              <div class="bubble-text">${escapeHtml(msg.content)}</div>
            </div>
          </div>
        `;
      } else {
        // Assistant Message
        const provider = msg.llmProvider || '';
        let providerBadge = '';
        if (provider === 'gemini') {
          providerBadge = '<span class="llm-tag gemini">🔵 Gemini 1.5 Flash</span>';
        } else if (provider === 'groq') {
          providerBadge = '<span class="llm-tag groq">🟠 Groq Llama 3.1 (Fallback)</span>';
        }

        const formattedContent = formatMarkdown(msg.content);
        const sourcesHtml = renderSourcesAccordion(msg.sources, idx);

        row.innerHTML = `
          <div class="avatar assistant-avatar">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"></path>
            </svg>
          </div>
          <div class="message-bubble-wrap">
            <div class="message-meta-header">
              <span>DocuMind Assistant</span>
              ${providerBadge}
            </div>
            <div class="message-bubble assistant-bubble">
              <div class="bubble-text">${formattedContent}</div>
              ${sourcesHtml}
            </div>
            <div class="message-actions-bar">
              <button class="btn-bubble-action btn-copy" data-msg-idx="${idx}" title="Copy answer">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                </svg>
                <span>Copy</span>
              </button>
            </div>
          </div>
        `;

        // Copy button listener
        const copyBtn = row.querySelector('.btn-copy');
        if (copyBtn) {
          copyBtn.addEventListener('click', () => {
            navigator.clipboard.writeText(msg.content);
            copyBtn.innerHTML = `
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2.5">
                <polyline points="20 6 9 17 4 12"></polyline>
              </svg>
              <span style="color:#6ee7b7;">Copied!</span>
            `;
            setTimeout(() => {
              copyBtn.innerHTML = `
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                </svg>
                <span>Copy</span>
              `;
            }, 1800);
          });
        }

        // Toggle sources drawer
        const toggleBtn = row.querySelector('.sources-toggle-btn');
        if (toggleBtn) {
          toggleBtn.addEventListener('click', () => {
            const content = row.querySelector('.sources-content');
            const icon = row.querySelector('.toggle-arrow');
            if (content) {
              const isHidden = content.classList.contains('hidden');
              content.classList.toggle('hidden', !isHidden);
              if (icon) icon.textContent = isHidden ? '▲' : '▼';
            }
          });
        }
      }

      els.chatStream.appendChild(row);
    });

    scrollToBottom();
  }

  function renderSourcesAccordion(sources, msgIdx) {
    if (!sources || sources.length === 0) return '';

    const uniqueFiles = [...new Set(sources.map(s => s.filename).filter(Boolean))];
    const fileSummary = uniqueFiles.length === 1
      ? `from ${escapeHtml(uniqueFiles[0])}`
      : `across ${uniqueFiles.length} documents`;

    const itemsHtml = sources.map((s, i) => {
      const scorePct = Math.min(100, Math.round((s.score || 0) * 100));
      return `
        <div class="source-item">
          <div class="source-item-header">
            <span class="source-doc-ref">📑 Excerpt #${i + 1} · 📄 ${escapeHtml(s.filename)} (Page ${s.page})</span>
            <span class="source-score-pill">${scorePct}% Match</span>
          </div>
          <div class="source-excerpt">"${escapeHtml(s.text.slice(0, 320))}${s.text.length > 320 ? '…' : ''}"</div>
        </div>
      `;
    }).join('');

    return `
      <div class="sources-card">
        <button class="sources-toggle-btn" type="button">
          <span>📎 View ${sources.length} Grounded Excerpt${sources.length === 1 ? '' : 's'} (${fileSummary})</span>
          <span class="toggle-arrow">▼</span>
        </button>
        <div class="sources-content hidden">
          ${itemsHtml}
        </div>
      </div>
    `;
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      els.messagesContainer.scrollTop = els.messagesContainer.scrollHeight;
    });
  }

  // ── Markdown Parser ──────────────────────────────────────────────────────
  function formatMarkdown(text) {
    if (!text) return '';

    // First escape raw HTML
    let md = escapeHtml(text);

    // Citations pattern: [Source: filename, Page: X]
    md = md.replace(/\[Source:\s*([^,\]]+),\s*Page:\s*(\d+)\]/gi, (match, file, page) => {
      return `<span class="citation-inline" title="Grounding Source">📄 ${file.trim()} · p.${page}</span>`;
    });

    // Code blocks ```code```
    md = md.replace(/```([a-z0-9_-]*)\n([\s\S]*?)```/g, (match, lang, code) => {
      return `<pre><code>${code.trim()}</code></pre>`;
    });

    // Inline code `code`
    md = md.replace(/`([^`]+)`/g, '<code>$1</code>');

    // Bold **text**
    md = md.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

    // Italic *text*
    md = md.replace(/\*([^*]+)\*/g, '<em>$1</em>');

    // Headings
    md = md.replace(/^### (.*$)/gim, '<h3>$1</h3>');
    md = md.replace(/^## (.*$)/gim, '<h2>$1</h2>');
    md = md.replace(/^# (.*$)/gim, '<h1>$1</h1>');

    // Bullet points
    md = md.replace(/^\s*[-*]\s+(.*$)/gim, '<li>$1</li>');
    md = md.replace(/(<li>.*<\/li>)/gms, '<ul>$1</ul>');

    // Blockquotes
    md = md.replace(/^>\s+(.*$)/gim, '<blockquote>$1</blockquote>');

    // Paragraph line breaks
    const paragraphs = md.split(/\n{2,}/).map(p => {
      p = p.trim();
      if (p.startsWith('<h') || p.startsWith('<pre') || p.startsWith('<ul') || p.startsWith('<block')) {
        return p;
      }
      return `<p>${p.replace(/\n/g, '<br>')}</p>`;
    });

    return paragraphs.join('\n');
  }

  function escapeHtml(str) {
    if (!str) return '';
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  // ── Settings Modal ───────────────────────────────────────────────────────
  function openSettingsModal() {
    els.settingsStatusBox.className = 'settings-status-box hidden';
    els.settingsStatusBox.textContent = '';
    els.settingsModal.classList.remove('hidden');
    els.inputGoogleKey.focus();
  }

  function closeSettingsModal() {
    els.settingsModal.classList.add('hidden');
  }

  async function saveApiKeys() {
    const googleKey = els.inputGoogleKey.value.trim();
    const groqKey = els.inputGroqKey.value.trim();

    if (!googleKey && !groqKey) {
      showSettingsStatus('Please enter at least a Google API key.', 'error');
      return;
    }

    els.saveBtnText.textContent = 'Saving & Verifying...';
    els.saveBtnSpinner.classList.remove('hidden');
    els.btnSaveKeys.disabled = true;

    try {
      const payload = { persist: true };
      if (googleKey) payload.google_api_key = googleKey;
      if (groqKey) payload.groq_api_key = groqKey;

      const res = await fetch(`${API_BASE}/api/config/keys`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      const data = await res.json();

      if (res.ok) {
        showSettingsStatus('Keys configured and saved successfully!', 'success');
        showToast('API keys saved and activated!', 'success');
        els.inputGoogleKey.value = '';
        els.inputGroqKey.value = '';
        await checkStatus();
        setTimeout(closeSettingsModal, 900);
      } else {
        showSettingsStatus(data.detail || 'Failed to save keys', 'error');
      }
    } catch (e) {
      showSettingsStatus(`Error: ${e.message}`, 'error');
    } finally {
      els.saveBtnText.textContent = 'Save & Apply Keys';
      els.saveBtnSpinner.classList.add('hidden');
      els.btnSaveKeys.disabled = false;
    }
  }

  function showSettingsStatus(msg, type) {
    els.settingsStatusBox.className = `settings-status-box ${type}`;
    els.settingsStatusBox.textContent = msg;
    els.settingsStatusBox.classList.remove('hidden');
  }

  // ── Toast Notifications ──────────────────────────────────────────────────
  function showToast(message, type = 'info', duration = 3500) {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;

    const icons = {
      success: '✅',
      error: '❌',
      info: 'ℹ️',
    };

    toast.innerHTML = `
      <span>${icons[type] || 'ℹ️'}</span>
      <span>${escapeHtml(message)}</span>
    `;

    els.toastContainer.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(10px)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, duration);
  }
});
