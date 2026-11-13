// Only the icons we use are imported, so the bundle stays small.
import {
  Activity,
  BarChart3,
  Check,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  FlaskConical,
  Info,
  LayoutDashboard,
  ListChecks,
  LogIn,
  LogOut,
  Menu,
  Moon,
  Settings,
  ShieldCheck,
  Sun,
  UserPlus,
  Users,
  History,
  createElement,
} from 'lucide';

const ICONS = {
  Activity,
  BarChart3,
  Check,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  FlaskConical,
  History,
  Info,
  LayoutDashboard,
  ListChecks,
  LogIn,
  LogOut,
  Menu,
  Moon,
  Settings,
  ShieldCheck,
  Sun,
  UserPlus,
  Users,
};

export function icon(name, size = 18) {
  const node = ICONS[name] ?? Info;
  const svg = createElement(node);
  svg.setAttribute('width', String(size));
  svg.setAttribute('height', String(size));
  svg.setAttribute('aria-hidden', 'true');
  svg.classList.add('icon');
  return svg;
}
