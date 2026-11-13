// The owner's review page (phase 6): login, the blinded queue, one item at a time.
//
// What the page shows is what the API sends: photos by position, their role,
// a short pseudonymous code. It never receives why an item is in the queue,
// so it cannot show it (blinded review). All text goes through h(), never
// innerHTML, so nothing from the API can inject markup.
import { card } from '../components/card.js';
import { h } from '../dom.js';
import { icon } from '../icons.js';
import {
  decisionPayload,
  itemFromHash,
  nextUndecided,
  progressText,
  toggleMark,
  verdictLabel,
} from './review-model.js';

export async function renderReview(container, { api }) {
  const status = h('p', { class: 'muted', role: 'status' }, 'Loading…');
  container.append(status);
  try {
    const session = await api.session();
    status.remove();
    if (!session.password_set) return container.append(noPassword());
    if (!session.authenticated) return container.append(loginForm(container, api));
    const number = itemFromHash(window.location.hash);
    if (number === null) return await renderQueue(container, api);
    return await renderItem(container, api, number);
  } catch (error) {
    status.textContent = `Could not load the review: ${error.message}`;
  }
}

function rerender(container, api) {
  container.replaceChildren();
  renderReview(container, { api });
}

function noPassword() {
  return card({
    title: 'Set a password first',
    iconName: 'LogIn',
    children: [
      h('p', {}, 'The review shows employee photos, so it needs a password. In a terminal, run:'),
      h('pre', { class: 'code' }, 'make lab CMD="review set-password"'),
      h('p', { class: 'muted' }, 'Then restart the app and reload this page.'),
    ],
  });
}

function loginForm(container, api) {
  const input = h('input', {
    type: 'password',
    id: 'review-password',
    autocomplete: 'current-password',
    required: true,
    minlength: 1,
  });
  const error = h('p', { class: 'form-error', role: 'alert' });
  const button = h('button', { class: 'button button-primary', type: 'submit' }, 'Log in');
  const form = h(
    'form',
    { class: 'login-form' },
    h('label', { for: 'review-password' }, 'Review password'),
    input,
    error,
    button,
  );
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    button.disabled = true;
    error.textContent = '';
    try {
      await api.login(input.value);
      input.value = '';
      rerender(container, api);
    } catch (e) {
      error.textContent = e.message;
      button.disabled = false;
      input.select();
    }
  });
  queueMicrotask(() => input.focus());
  return card({
    title: 'Owner login',
    iconName: 'LogIn',
    className: 'login-card',
    children: [
      h('p', { class: 'muted' }, 'Local only. Photos are shown on this machine and nowhere else.'),
      form,
    ],
  });
}

function toolbar(container, api, extra = []) {
  const logout = h(
    'button',
    { class: 'button', type: 'button' },
    icon('LogOut', 16),
    h('span', {}, 'Log out'),
  );
  logout.addEventListener('click', async () => {
    await api.logout().catch(() => null);
    window.location.hash = '#/review';
    rerender(container, api);
  });
  return h('div', { class: 'review-toolbar' }, ...extra, h('span', { class: 'spacer' }), logout);
}

async function renderQueue(container, api) {
  const queue = await api.reviewQueue();
  const next = nextUndecided(queue.entries, 0);
  const start = next
    ? h('a', { class: 'button button-primary', href: `#/review/${next}` }, 'Continue reviewing')
    : h('span', { class: 'pill pill-ok' }, 'All items decided');
  container.append(
    toolbar(container, api, [start]),
    card({
      title: 'Review queue',
      iconName: 'ListChecks',
      children: [
        h('p', {}, progressText(queue)),
        h('progress', { max: queue.items, value: queue.decided, class: 'progress' }),
        h(
          'p',
          { class: 'muted' },
          'Each item shows one person’s photos (registration first) or two people side by side. ' +
            'Answer what you see; the reason an item is here is deliberately not shown.',
        ),
        h(
          'ol',
          { class: 'queue-list' },
          queue.entries.map((e) =>
            h(
              'li',
              {},
              h(
                'a',
                { href: `#/review/${e.item}`, class: e.decided ? 'is-done' : '' },
                e.decided ? icon('Check', 14) : null,
                h('span', {}, `Item ${e.item}`),
                h(
                  'span',
                  { class: 'muted' },
                  e.kind === 'pair' ? 'two people' : `${e.photos} photos`,
                ),
              ),
            ),
          ),
        ),
      ],
    }),
  );
}

async function renderItem(container, api, number) {
  const [item, queue] = await Promise.all([api.reviewItem(number), api.reviewQueue()]);
  let marked = new Set(item.decision?.marked ?? []);
  const message = h('p', { class: 'muted', role: 'status' });

  const tiles = item.sides.map((side) =>
    h(
      'section',
      { class: 'review-side' },
      h('h3', {}, side.label, h('span', { class: 'code-chip' }, side.code)),
      h(
        'div',
        { class: 'photo-grid' },
        side.photos.map((p) => photoTile(item.kind, p, marked, (next) => (marked = next))),
      ),
    ),
  );

  const buttons = item.verdicts.map((verdict, k) => {
    const b = h(
      'button',
      {
        class: `button verdict${item.decision?.verdict === verdict ? ' is-selected' : ''}`,
        type: 'button',
        'aria-keyshortcuts': String(k + 1),
      },
      h('kbd', {}, String(k + 1)),
      verdictLabel(verdict),
    );
    b.addEventListener('click', () => save(verdict));
    return b;
  });

  async function save(verdict) {
    message.textContent = 'Saving…';
    try {
      const payload = decisionPayload(item.kind, verdict, marked);
      await api.reviewDecide(number, payload.verdict, payload.marked);
      const after = await api.reviewQueue();
      const next = nextUndecided(after.entries, number);
      window.location.hash = next ? `#/review/${next}` : '#/review';
    } catch (e) {
      message.textContent = `Not saved: ${e.message}`;
    }
  }

  const onKey = (event) => {
    if (!document.body.contains(container) || event.target.closest?.('input, textarea')) return;
    const k = Number(event.key);
    if (k >= 1 && k <= item.verdicts.length) save(item.verdicts[k - 1]);
    else if (event.key === 'ArrowRight' && number < item.items)
      window.location.hash = `#/review/${number + 1}`;
    else if (event.key === 'ArrowLeft' && number > 1)
      window.location.hash = `#/review/${number - 1}`;
  };
  document.addEventListener('keydown', onKey);
  window.addEventListener('hashchange', () => document.removeEventListener('keydown', onKey), {
    once: true,
  });

  container.append(
    toolbar(container, api, [
      h('a', { class: 'button', href: '#/review' }, icon('ListChecks', 16), h('span', {}, 'Queue')),
      number > 1
        ? h(
            'a',
            { class: 'button', href: `#/review/${number - 1}`, 'aria-label': 'Previous item' },
            icon('ChevronLeft', 16),
          )
        : null,
      h('span', { class: 'pill pill-muted' }, `Item ${number} of ${item.items}`),
      number < item.items
        ? h(
            'a',
            { class: 'button', href: `#/review/${number + 1}`, 'aria-label': 'Next item' },
            icon('ChevronRight', 16),
          )
        : null,
      h('span', { class: 'muted' }, progressText(queue)),
    ]),
    card({
      children: [
        h('p', { class: 'review-question' }, item.question),
        item.kind === 'identity'
          ? h(
              'p',
              { class: 'muted' },
              'Click a photo to mark it as someone else. Keys 1–4 answer, ← → move.',
            )
          : h('p', { class: 'muted' }, 'Keys 1–3 answer, ← → move.'),
        h('div', { class: item.kind === 'pair' ? 'review-pair' : '' }, tiles),
        h('div', { class: 'verdicts' }, buttons),
        item.decision
          ? h('p', { class: 'muted' }, `Saved answer: ${verdictLabel(item.decision.verdict)}`)
          : null,
        message,
      ],
    }),
  );
}

function photoTile(kind, photo, marked, setMarked) {
  const img = h('img', {
    src: photo.url,
    alt: `${photo.role} photo ${photo.index + 1}`,
    width: 112,
    height: 112,
    loading: 'lazy',
    decoding: 'async',
    referrerpolicy: 'no-referrer',
  });
  const caption = h(
    'span',
    { class: 'tile-caption' },
    photo.role === 'registration' ? 'Registration' : `Photo ${photo.index + 1}`,
  );
  if (kind !== 'identity' || photo.role === 'registration') {
    return h(
      'figure',
      { class: `photo-tile${photo.role === 'registration' ? ' is-reg' : ''}` },
      img,
      caption,
    );
  }
  const button = h(
    'button',
    { class: 'photo-tile', type: 'button', 'aria-pressed': String(marked.has(photo.index)) },
    img,
    caption,
  );
  button.addEventListener('click', () => {
    const next = toggleMark(marked, photo.index);
    marked.clear();
    next.forEach((v) => marked.add(v));
    setMarked(marked);
    button.setAttribute('aria-pressed', String(marked.has(photo.index)));
  });
  return button;
}
