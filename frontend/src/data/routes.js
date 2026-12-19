// Navigation. `phase` = the plan phase that fills the page; `privateOnly` pages
// never appear in the public demo build.
export const ROUTES = [
  { id: 'overview', title: 'Overview', icon: 'LayoutDashboard', group: 'Workspace' },
  {
    id: 'benchmarks',
    title: 'Benchmarks',
    icon: 'BarChart3',
    group: 'Research',
    phase: 4,
    summary:
      'Pretrained face models compared on identity-disjoint protocols, with confidence intervals.',
  },
  {
    id: 'quality',
    title: 'Data quality',
    icon: 'ShieldCheck',
    group: 'Research',
    phase: 6,
    summary:
      'Label-noise audit: wrong-person photos and duplicate enrolments, measured before any accuracy claim.',
  },
  {
    id: 'studies',
    title: 'Studies',
    icon: 'FlaskConical',
    group: 'Research',
    phase: 7,
    summary: 'Cross-quality gap, model and detector comparison, template ageing and image quality.',
  },
  {
    id: 'review',
    title: 'Review queue',
    icon: 'ListChecks',
    group: 'Operations',
    phase: 6,
    privateOnly: true,
    summary: 'Owner-only review of flagged identities on this machine.',
  },
  {
    id: 'enrolment',
    title: 'Enrolment',
    icon: 'UserPlus',
    group: 'Operations',
    phase: 12,
    summary: 'Add a person to the gallery and verify or identify, with no model retraining.',
  },
  {
    id: 'volunteers',
    title: 'Volunteers',
    icon: 'Users',
    group: 'Operations',
    phase: 13,
    privateOnly: true,
    summary:
      'Consent-based generalisation checks on adult volunteers, reported as individual cases.',
  },
  {
    id: 'runs',
    title: 'Runs',
    icon: 'History',
    group: 'System',
    phase: 4,
    summary: 'Every experiment with its config, data hash and metrics.',
  },
  {
    id: 'settings',
    title: 'Settings',
    icon: 'Settings',
    group: 'System',
    phase: 14,
    summary: 'Interface preferences and system limits.',
  },
];

export function routesForMode(mode) {
  // Fail closed: private-only pages appear only in an explicit private build.
  return ROUTES.filter((route) => mode === 'private' || !route.privateOnly);
}
