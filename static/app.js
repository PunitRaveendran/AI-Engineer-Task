let cachedMessages = [];

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function basename(pathStr) {
  if (!pathStr) return '';
  const parts = String(pathStr).split(/[/\\]/);
  return parts[parts.length - 1] || pathStr;
}

function showUploadStatus(message, isError = false) {
  const banner = document.getElementById('upload-status');
  banner.textContent = message;
  banner.classList.toggle('is-error', isError);
  banner.hidden = false;
  setTimeout(() => {
    banner.hidden = true;
  }, 4500);
}

async function fetchHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    const modeEl = document.getElementById('app-mode');
    const isLlm = data.mode === 'llm';
    modeEl.classList.toggle('is-llm', isLlm);
    modeEl.querySelector('.mode-label').textContent = isLlm ? 'LLM Mode' : 'Offline Mode';
    document.getElementById('chat-source').textContent =
      basename(data.active_chat) + ' (' + data.message_count + ' msgs)';
  } catch (err) {
    console.error('Health fetch failed:', err);
  }
}

function renderMessages(filterText = '') {
  const container = document.getElementById('messages-list');
  const q = filterText.trim().toLowerCase();
  const filtered = q
    ? cachedMessages.filter(
        (m) =>
          (m.sender || '').toLowerCase().includes(q) ||
          (m.text || '').toLowerCase().includes(q)
      )
    : cachedMessages.slice(-40);

  if (!filtered.length) {
    container.innerHTML = '<p class="empty-note">No matching messages.</p>';
    return;
  }

  container.innerHTML = filtered
    .map((msg) => {
      const isSys = !msg.sender;
      const sender = escapeHtml(msg.sender || 'System');
      const text = escapeHtml((msg.text || '').slice(0, 180));
      return (
        '<div class="msg-row">' +
        '<span class="msg-line">L' + msg.line_start + '</span>' +
        '<div><span class="msg-sender ' + (isSys ? 'is-system' : '') + '">' + sender + ':</span>' +
        '<span class="msg-body">' + text + '</span></div>' +
        '</div>'
      );
    })
    .join('');
}

async function fetchMessages() {
  try {
    const res = await fetch('/api/messages');
    const data = await res.json();
    cachedMessages = data.messages || [];
    const participants = data.participants || [];
    document.getElementById('chat-participants').textContent =
      participants.length ? participants.join(', ') : 'No participants';
    renderMessages(document.getElementById('message-filter').value);
  } catch (err) {
    console.error('Messages fetch failed:', err);
  }
}

function renderState(state) {
  const decisions = state.decisions || [];
  const tasks = state.tasks || [];
  const openItems = state.open_items || [];
  const deadlines = state.deadlines || [];

  document.getElementById('state-stats').innerHTML =
    '<span class="stat-chip">' + decisions.length + ' decisions</span>' +
    '<span class="stat-chip">' + tasks.length + ' tasks</span>' +
    '<span class="stat-chip">' + openItems.length + ' open</span>' +
    '<span class="stat-chip">' + deadlines.length + ' deadlines</span>';

  document.getElementById('decisions-list').innerHTML =
    decisions
      .map(
        (d) =>
          '<div class="state-item">' +
          '<div class="state-row">' +
          '<div><span class="state-title">' + escapeHtml(d.topic) + ':</span> ' + escapeHtml(d.current_decision) + '</div>' +
          '<span class="status-badge status-' + escapeHtml(d.status) + '">' + escapeHtml(d.status) + '</span>' +
          '</div>' +
          (d.history && d.history.length
            ? '<div class="state-sub">Previously: ' + escapeHtml(d.history.slice(-2).join(' -> ')) + '</div>'
            : '') +
          '</div>'
      )
      .join('') || '<p class="empty-note">No decisions found.</p>';

  document.getElementById('tasks-list').innerHTML =
    tasks
      .map(
        (t) =>
          '<div class="state-item">' +
          '<div class="state-row">' +
          '<div><span class="state-title">' + escapeHtml(t.task) + '</span> &middot; ' + escapeHtml(t.owner || 'Unassigned') + '</div>' +
          '<span class="status-badge status-' + escapeHtml(t.status) + '">' + escapeHtml(t.status.replace('_', ' ')) + '</span>' +
          '</div>' +
          '</div>'
      )
      .join('') || '<p class="empty-note">No tasks found.</p>';

  document.getElementById('open-items-list').innerHTML =
    openItems
      .map(
        (o) =>
          '<div class="state-item">' +
          '<div class="state-row">' +
          '<span class="state-title">' + escapeHtml(o.item) + '</span>' +
          '<span class="status-badge status-' + escapeHtml(o.category) + '">' + escapeHtml(o.category.replace('_', ' ')) + '</span>' +
          '</div>' +
          '</div>'
      )
      .join('') || '<p class="empty-note">No open items.</p>';

  document.getElementById('deadlines-list').innerHTML =
    deadlines
      .map(
        (dl) =>
          '<div class="state-item">' +
          '<div class="state-row">' +
          '<span class="state-title">' + escapeHtml(dl.label) + '</span>' +
          '<span class="stat-chip">' + escapeHtml(dl.current_date) + '</span>' +
          '</div>' +
          (dl.previous_dates && dl.previous_dates.length
            ? '<div class="state-sub">Shifted from: ' + escapeHtml(dl.previous_dates.join(', ')) + '</div>'
            : '') +
          '</div>'
      )
      .join('') || '<p class="empty-note">No deadlines recorded.</p>';
}

async function fetchState() {
  try {
    const res = await fetch('/api/state');
    const state = await res.json();
    renderState(state);
  } catch (err) {
    console.error('State fetch failed:', err);
  }
}

async function runQuestion(q) {
  const btn = document.getElementById('qa-submit-btn');
  btn.disabled = true;
  btn.textContent = 'Checking...';
  try {
    const res = await fetch('/api/qa', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q }),
    });
    const data = await res.json();
    document.getElementById('qa-result').style.display = 'block';
    document.getElementById('qa-answer').textContent = data.answer;

    const confEl = document.getElementById('qa-confidence');
    confEl.textContent = data.abstained ? 'abstained' : (data.confidence || 'medium') + ' · ' + (data.mode || '');
    confEl.classList.toggle('is-abstained', Boolean(data.abstained));

    const evList = document.getElementById('qa-evidence-list');
    evList.innerHTML = '';
    if (data.evidence && data.evidence.length > 0) {
      data.evidence.forEach((ev) => {
        const box = document.createElement('div');
        box.className = 'evidence-box';
        box.innerHTML =
          '<div class="evidence-meta">' +
          '<span><strong>' + escapeHtml(ev.sender) + '</strong> &middot; ' + escapeHtml(ev.timestamp) + '</span>' +
          '<span class="evidence-lines">L' + ev.line_start + '-' + ev.line_end + '</span>' +
          '</div>' +
          '<div class="evidence-quote">"' + escapeHtml(ev.quote) + '"</div>';
        evList.appendChild(box);
      });
      document.getElementById('qa-evidence-container').style.display = 'block';
    } else {
      document.getElementById('qa-evidence-container').style.display = 'none';
    }
  } catch (err) {
    showUploadStatus('Failed to answer question: ' + err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Ask';
  }
}

document.getElementById('qa-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = document.getElementById('qa-question').value.trim();
  if (!q) return;
  await runQuestion(q);
});

document.querySelectorAll('.chip[data-q]').forEach((chip) => {
  chip.addEventListener('click', () => {
    const q = chip.getAttribute('data-q');
    document.getElementById('qa-question').value = q;
    runQuestion(q);
  });
});

document.getElementById('message-filter').addEventListener('input', (e) => {
  renderMessages(e.target.value);
});

document.getElementById('chat-file-input').addEventListener('change', (e) => {
  const file = e.target.files && e.target.files[0];
  document.getElementById('file-picker-label').textContent = file ? file.name : 'Choose .txt';
});

document.getElementById('upload-btn').addEventListener('click', async () => {
  const input = document.getElementById('chat-file-input');
  if (!input.files || input.files.length === 0) {
    showUploadStatus('Choose a .txt WhatsApp export first.', true);
    return;
  }
  const btn = document.getElementById('upload-btn');
  const originalText = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Parsing & Analyzing...';
  showUploadStatus('Analyzing chat file... Please wait a few seconds.');

  const formData = new FormData();
  formData.append('file', input.files[0]);
  try {
    const res = await fetch('/api/upload', { method: 'POST', body: formData });
    if (!res.ok) throw new Error(await res.text());
    const payload = await res.json();
    showUploadStatus('Loaded ' + basename(payload.chat.source_name) + ' (' + payload.chat.message_count + ' messages).');
    await fetchHealth();
    await fetchMessages();
    if (payload.state) {
      renderState(payload.state);
    } else {
      await fetchState();
    }
  } catch (err) {
    showUploadStatus('Upload failed: ' + err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = originalText;
  }
});

fetchHealth();
fetchMessages();
fetchState();
