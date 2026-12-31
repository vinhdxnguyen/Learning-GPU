// Small building blocks shared by all chapters.
export const cmp = (cpu, gpu) => `<div class="cmp"><div class="c"><b>CPU</b>${cpu}</div><div class="g"><b>GPU</b>${gpu}</div></div>`;
export const key = (title, text) => `<div class="key"><b>${title}</b><p>${text}</p></div>`;
export const note = text => `<div class="note"><p>${text}</p></div>`;
export const code = text => `<div class="code"><pre><code>${text.trim().replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code></pre></div>`;
export const chart = id => `<figure data-chart="${id}"></figure>`;
export const drawing = (id, caption) => `<figure><div class="draw" data-figure="${id}"></div><figcaption>${caption}</figcaption></figure>`;
export const practice = (id, text) => `<a class="try" href="#practice-${id}"><span>Practice</span><div>${text}</div></a>`;
export const table = (head, rows) => `<table class="stack"><thead><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
