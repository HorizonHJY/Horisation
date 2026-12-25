/**
 * The site's map, in one place.
 *
 * The sidebar renders it. It lives here rather than inside Sidebar.jsx so
 * that anything else that ever needs the map reads the same one.
 *
 * `feature` gates an item through features.js; an item without one is open
 * to every member. Sections with nothing visible are not rendered.
 * `dock` puts an item on the phone's bottom switcher (lib/navDock.js);
 * `dockLabel` is a shorter name for that narrow slot.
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
  MapPin,
  Globe,
  Moon,
  Sparkles,
  ClipboardList,
  Route,
  Receipt,
  Brain,
  Cat,
  Sprout,
  VenetianMask,
  Rat,
  UserCog,
  ServerCog,
  History,
} from 'lucide-react'

/* `guest` says whether a signed-out visitor can open this page. The sidebar
   drops guest-only hidden items; the public server endpoints behind them
   decide what, if anything, a guest actually gets back. Private pages are
   also blocked at the route level, so this field only tightens the sidebar;
   it is not a security gate. */
export const NAV_SECTIONS = [
  {
    key: 'main', title: 'nav.main',
    items: [
      { to: '/home',  icon: Home,     label: 'nav.home',  guest: true },
    ],
  },
  /* Trade and Social were one "Community" group until 2026-12-24. `dock`
     marks the (at most three) pages a group shows on the phone's bottom
     switcher; FX and Places are menu-only. */
  {
    key: 'trade', title: 'nav.trade',
    items: [
      { to: '/market',   icon: Store,         label: 'nav.market',        guest: true, dock: true },
      { to: '/tasks',    icon: Megaphone,     label: 'nav.tasks',         guest: true, dock: true },
      { to: '/sublets',  icon: KeyRound,      label: 'nav.sublets',       guest: true, dock: true },
      { to: '/fx',       icon: Banknote,      label: 'nav.fx',            guest: true },
    ],
  },
  {
    key: 'social', title: 'nav.social',
    items: [
      { to: '/friends',  icon: UserRound,     label: 'nav.friends',       dock: true },
      { to: '/groups',   icon: Users,         label: 'nav.groups',        dock: true },
      { to: '/feedback', icon: MessageSquare, label: 'nav.messageBoard',  guest: true, dock: true },
      { to: '/places',   icon: MapPin,        label: 'nav.places' },
    ],
  },
  /* For Fun sits above Game: the solo pages (tarot, BaZi, MBTI) are opened
     far more often than the multiplayer rooms, so they get the shorter reach. */
  {
    key: 'fun', title: 'nav.fun',
    items: [
      { to: '/tarot',             icon: Moon,     label: 'nav.tarot',         guest: true, dock: true },
      { to: '/bazi',              icon: Sparkles, label: 'nav.bazi',          guest: true, dock: true },
      { to: '/mbti',              icon: Brain,    label: 'nav.mbti',          guest: true, dock: true },
      /* Pet and Farm are horizon-only closed betas; mirror PET_CLOSED_BETA
         and FARM_CLOSED_BETA here and in App.jsx when opening either. */
      { to: '/pet',               icon: Cat,      label: 'nav.pet',           roleOnly: 'horizon' },
      { to: '/farm',              icon: Sprout,   label: 'nav.farm',          roleOnly: 'horizon' },
    ],
  },
  {
    key: 'game', title: 'nav.game',
    items: [
      { to: '/fun/gomoku-online',  icon: Globe,  label: 'nav.gomoku', dockLabel: 'nav.dock.gomoku', feature: 'onlineGomoku', dock: true },
      { to: '/fun/truth-or-dare',  icon: Sparkles, label: 'nav.truthOrDare', dock: true },
      { to: '/fun/undercover',     icon: VenetianMask, label: 'nav.undercover', dockLabel: 'nav.dock.undercover', dock: true },
      { to: '/fun/cheese-thief',   icon: Rat, label: 'nav.cheeseThief' },
    ],
  },
  {
    key: 'toolkit', title: 'nav.toolkit',
    items: [
      { to: '/hormemo',    icon: ClipboardList, label: 'nav.memo', dock: true },
      { to: '/travel',     icon: Route,         label: 'nav.travel', dockLabel: 'nav.dock.travel', guest: true, dock: true },
      { to: '/bill-split', icon: Receipt,       label: 'nav.billSplit',     feature: 'billSplit', dock: true },
    ],
  },
]

/* Settings is not a section: the sidebar pins it in the footer under the
   scrollable map, next to Log Out, so it is always one tap away. Signed-in
   only; a guest has nothing to set. */
export const SETTINGS_ITEM = { to: '/profile', icon: Settings, label: 'nav.settings' }

/* Pages that have a title but no sidebar entry of their own. */
const EXTRA_PAGE_ICONS = {
  '/admin': UserCog,
  '/admin/system': ServerCog,
  '/tarot/history': History,
}

/** The icon a page shows beside its title: the same one the sidebar shows
 *  for that route, so a page is recognised by one picture everywhere. Every
 *  page title takes its icon from here (PageHead's `icon`, or `PageIcon` on a
 *  page that draws its own title); none picks a glyph of its own. */
export function pageIcon(path) {
  if (EXTRA_PAGE_ICONS[path]) return EXTRA_PAGE_ICONS[path]
  if (path === SETTINGS_ITEM.to) return SETTINGS_ITEM.icon
  for (const section of NAV_SECTIONS) {
    const item = section.items.find(i => i.to === path)
    if (item) return item.icon
  }
  return null
}

/** Every route that has a page title, for the checks. */
export const TITLED_ROUTES = [
  ...NAV_SECTIONS.flatMap(s => s.items.map(i => i.to)).filter(to => to !== '/home' && to !== '/hormemo'),
  SETTINGS_ITEM.to,
  ...Object.keys(EXTRA_PAGE_ICONS),
]
