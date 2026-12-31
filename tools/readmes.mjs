// Writes the README of every practice folder from content/practice.js.
import { PRACTICE, commands } from '../content/practice.js';
import { writeFileSync } from 'fs';
const strip = s => s.replace(/<code>(.*?)<\/code>/g, '`$1`').replace(/<b>(.*?)<\/b>/g, '**$1**').replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&amp;/g, '&').trim();
for (const p of PRACTICE) writeFileSync(new URL(`../practice/${p.id}/README.md`, import.meta.url), `# ${p.title}

${strip(p.goal)} The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#${p.lesson}

## Run

${commands(p).split('\n').slice(1).map(l => l ? `    ${l}` : '').join('\n')}

## Checked

${strip(p.checked)}

## Change it

${p.tasks.map((t, i) => `${i + 1}. ${strip(t)}`).join('\n')}
`);
