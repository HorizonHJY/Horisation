/**
 * The site's map, in one place.
 *
 * The sidebar renders it. It lives here rather than inside Sidebar.jsx so
 * that anything else that ever needs the map reads the same one.
 *
 * `feature` gates an item through features.js; an item without one is open
 * to every member. Sections with nothing visible are not rendered.
 */

import {
  Home,
  Settings,
  Store,
  KeyRound,
  Banknote,
  Megaphone,
  MessageSquare,
  UserRound,
  Users,
  Globe,
  Moon,
  Sparkles,
  ClipboardList,
  Route,
  Receipt,
  Brain,
  Cat,
  VenetianMask,
} from 'lucide-react'

/* `guest` says whether a signed-out visitor can open this page. The sidebar
   drops guest-only hidden items; the public server endpoints behind them
   decide what, if anything, a guest actually gets back. Private pages are
   also blocked at the route level, so this field only tightens the sidebar;
   it is not a security gate. */
export const NAV_SECTIONS = [
  {
    key: 'main', title: 'Main',
    items: [
      { to: '/home',  icon: Home,     label: 'Home',  guest: true },
    ],
  },
  {
    key: 'community', title: 'Community',
    items: [
      { to: '/market',   icon: Store,         label: 'Market',        guest: true },
      { to: '/sublets',  icon: KeyRound,      label: 'Sublets',       guest: true },
      { to: '/fx',       icon: Banknote,      label: 'FX',            guest: true },
      { to: '/tasks',    icon: Megaphone,     label: 'Tasks',         guest: true },
      { to: '/feedback', icon: MessageSquare, label: 'Message Board', guest: true },
      { to: '/friends',  icon: UserRound,     label: 'Friends' },
      { to: '/groups',   icon: Users,         label: 'Groups' },
    ],
  },
  /* For Fun sits above Game: the solo pages (tarot, BaZi, MBTI) are opened
     far more often than the multiplayer rooms, so they get the shorter reach. */
  {
    key: 'fun', title: 'For Fun',
    items: [
      { to: '/tarot',             icon: Moon,     label: 'Tarot',         guest: true },
      { to: '/bazi',              icon: Sparkles, label: 'BaZi',          guest: true },
      { to: '/mbti',              icon: Brain,    label: 'MBTI',          guest: true },
      /* Pet is in closed beta — horizon only. Backend keeps the same gate in
         pet_controller.PET_CLOSED_BETA; drop this line to open the entry. */
      { to: '/pet',               icon: Cat,      label: 'Pet',           roleOnly: 'horizon' },
    ],
  },
  {
    key: 'game', title: 'Game',
    items: [
      { to: '/fun/gomoku-online',  icon: Globe,  label: 'Online Gomoku', feature: 'onlineGomoku' },
      { to: '/fun/truth-or-dare',  icon: Sparkles, label: 'Truth or Dare' },
      { to: '/fun/undercover',     icon: VenetianMask, label: 'Who Is Undercover' },
    ],
  },
  {
    key: 'toolkit', title: 'Toolkit',
    items: [
      { to: '/hormemo',    icon: ClipboardList, label: 'Memo' },
      { to: '/travel',     icon: Route,         label: 'Travel Planner' },
      { to: '/bill-split', icon: Receipt,       label: 'Bill Split',     feature: 'billSplit' },
    ],
  },
]

/* Settings is not a section: the sidebar pins it in the footer under the
   scrollable map, next to Log Out, so it is always one tap away. Signed-in
   only; a guest has nothing to set. */
export const SETTINGS_ITEM = { to: '/profile', icon: Settings, label: 'Settings' }
