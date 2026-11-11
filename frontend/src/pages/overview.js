import { card, stat } from '../components/card.js';
import { PHASE_LABEL, PHASES } from '../data/phases.js';
import { h } from '../dom.js';

const STATUS_LABEL = { done: 'Done', active: 'In progress', planned: 'Planned' };

export async function renderOverview(container, { api, config }) {
  const statusGrid = h('div', { class: 'grid grid-4' }, skeletonStats(4));
  container.append(
    h(
      'section',
      { class: 'hero' },
      h('p', { class: 'eyebrow' }, 'Face recognition research & evaluation'),
      h('h2', { class: 'hero-title' }, 'BharatFace-1800'),
      h(
        'p',
        { class: 'hero-text' },
        config.isDemo
          ? 'A public demonstration of the lab interface. Every number and identity shown here is synthetic.'
          : 'Benchmarks, data-quality audits and CPU-ready face models built on a private attendance corpus. Nothing leaves this machine.',
      ),
    ),
    statusGrid,
    card({ title: 'Development roadmap', iconName: 'ListChecks', children: [timeline()] }),
  );

  const stats = [];
  try {
    const health = await api.health();
    stats.push(stat('API', 'Online', `v${health.version}`), stat('Mode', capital(health.mode)));
    if (config.isDemo) {
      const info = await api.demoInfo();
      stats.push(stat('Data', capital(info.data), 'No real people'), stat('Phase', PHASE_LABEL));
    } else {
      const system = await api.system();
      stats.push(
        stat('Workers', String(system.max_workers), `${system.memory_limit_gb} GB memory limit`),
        stat(
          'Dataset',
          system.dataset_configured ? 'Configured' : 'Not set',
          `Phase ${system.phase}`,
        ),
      );
    }
  } catch (error) {
    stats.push(
      stat('API', 'Offline', error.message),
      stat('Mode', capital(config.mode)),
      stat('Data', '—'),
      stat('Phase', PHASE_LABEL),
    );
  }
  statusGrid.replaceChildren(...stats.map((s) => card({ children: [s], className: 'card-stat' })));
}

function timeline() {
  return h(
    'ol',
    { class: 'timeline' },
    PHASES.map((p) =>
      h(
        'li',
        { class: `timeline-item is-${p.status}` },
        h('span', { class: 'timeline-dot', 'aria-hidden': 'true' }),
        h('span', { class: 'timeline-id' }, `P${p.id}`),
        h('span', { class: 'timeline-title' }, p.title),
        p.optional ? h('span', { class: 'tag' }, 'optional') : null,
        h('span', { class: `tag tag-${p.status}` }, STATUS_LABEL[p.status]),
      ),
    ),
  );
}

function skeletonStats(n) {
  return Array.from({ length: n }, () =>
    card({ className: 'card-stat', children: [h('div', { class: 'skeleton' })] }),
  );
}

function capital(text) {
  const s = String(text ?? '');
  return s.charAt(0).toUpperCase() + s.slice(1);
}
