async function fetchHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    document.getElementById('app-mode').textContent = 'Mode: ' + data.mode.toUpperCase();
    document.getElementById('chat-source').textContent = 'Active Chat: ' + data.active_chat + ' (' + data.message_count + ' messages)';
  } catch (err) { console.error('Health fetch failed:', err); }
}

async function fetchMessages() {
  try {
    const res = await fetch('/api/messages');
    const data = await res.json();
    const container = document.getElementById('messages-list');
    container.innerHTML = '';
    (data.messages || []).slice(-30).forEach(msg => {
      const el = document.createElement('div');
      el.style.padding = '4px 0';
      el.style.borderBottom = '1px solid #f1f5f9';
      el.innerHTML = '<strong>' + (msg.sender || 'System') + ':</strong> <span>' + msg.text.substring(0, 120) + '</span> <span style="color:#94a3b8;font-size:11px;">(L' + msg.line_start + ')</span>';
      container.appendChild(el);
    });
  } catch (err) { console.error('Messages fetch failed:', err); }
}

async function fetchState() {
  try {
    const res = await fetch('/api/state');
    const state = await res.json();
    document.getElementById('decisions-list').innerHTML = (state.decisions || []).map(d =>
      '<div style="margin-bottom:8px;"><strong>' + d.topic + ':</strong> ' + d.current_decision +
      (d.history && d.history.length ? '<div style="font-size:12px;color:#64748b;">(Previously: ' + d.history.slice(-2).join(' → ') + ')</div>' : '') + '</div>'
    ).join('') || '<p style="color:#94a3b8;">No decisions found</p>';

    document.getElementById('tasks-list').innerHTML = (state.tasks || []).map(t =>
      '<div style="margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;"><span><strong>' + t.task + '</strong>: ' + (t.owner || 'Unassigned') + '</span><span class="status-badge status-' + t.status + '">' + t.status + '</span></div>'
    ).join('') || '<p style="color:#94a3b8;">No tasks found</p>';

    document.getElementById('open-items-list').innerHTML = (state.open_items || []).map(o =>
      '<div style="margin-bottom:6px;">⚠️ <strong>' + o.item + '</strong> (' + o.category + ')</div>'
    ).join('') || '<p style="color:#94a3b8;">No open items</p>';

    document.getElementById('deadlines-list').innerHTML = (state.deadlines || []).map(dl =>
      '<div style="margin-bottom:6px;">📅 <strong>' + dl.label + ':</strong> ' + dl.current_date +
      (dl.previous_dates && dl.previous_dates.length ? ' <span style="font-size:12px;color:#64748b;">(was ' + dl.previous_dates.join(', ') + ')</span>' : '') + '</div>'
    ).join('') || '<p style="color:#94a3b8;">No deadlines recorded</p>';
  } catch (err) { console.error('State fetch failed:', err); }
}

document.getElementById('qa-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = document.getElementById('qa-question').value.trim();
  if (!q) return;
  const btn = document.getElementById('qa-submit-btn');
  btn.disabled = true; btn.textContent = 'Analyzing...';
  try {
    const res = await fetch('/api/qa', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: q}) });
    const data = await res.json();
    document.getElementById('qa-result').style.display = 'block';
    document.getElementById('qa-answer').textContent = data.answer;
    const evList = document.getElementById('qa-evidence-list');
    evList.innerHTML = '';
    if (data.evidence && data.evidence.length > 0) {
      data.evidence.forEach(ev => {
        const box = document.createElement('div');
        box.className = 'evidence-box';
        box.innerHTML = '<div><strong>' + ev.sender + '</strong> (' + ev.timestamp + ', lines ' + ev.line_start + '-' + ev.line_end + ')</div><em>"' + ev.quote + '"</em>';
        evList.appendChild(box);
      });
      document.getElementById('qa-evidence-container').style.display = 'block';
    } else {
      document.getElementById('qa-evidence-container').style.display = 'none';
    }
  } catch (err) { alert('Failed to get answer: ' + err.message); }
  finally { btn.disabled = false; btn.textContent = 'Ask Question'; }
});

document.getElementById('upload-btn').addEventListener('click', async () => {
  const input = document.getElementById('chat-file-input');
  if (!input.files || input.files.length === 0) { alert('Please choose a chat file first'); return; }
  const formData = new FormData();
  formData.append('file', input.files[0]);
  try {
    const res = await fetch('/api/upload', { method: 'POST', body: formData });
    if (!res.ok) throw new Error(await res.text());
    alert('Chat uploaded and parsed successfully!');
    await fetchHealth(); await fetchMessages(); await fetchState();
  } catch (err) { alert('Upload failed: ' + err.message); }
});

fetchHealth(); fetchMessages(); fetchState();
