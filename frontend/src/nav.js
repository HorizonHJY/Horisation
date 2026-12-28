/**
 * The site's map, in one place: the sidebar and the phone's bottom switcher
 * both render it (lib/navDock.js decides who sees what).
 *
 * Five sections at most, Home included; five entries at most in each. Past
 * that, a section holds groups (an item with its own `items`, five at most):
 * the sidebar lists the groups only, and a group's page is where one of its
 * pages is picked (pages/FunGroup.jsx). A new feature goes into a section
 * that exists. The rules: Doc/navigation.md.
 *
 * `feature` gates an item through features.js; an item without one is open
 * to every member. A section or group with nothing visible is not rendered.
 * `dockLabel` is a shorter name for the switcher's narrow slot, at most
 * about 70 px wide; keep it a part of the full label. A section's `icon` is
 * for the phone; the sidebar shows its title only.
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
  Spade,
  UserCog,
  ServerCog,
  History,
  ShoppingBag,
  MessagesSquare,
  Clover,
  Wrench,
  Gamepad2,
  PartyPopper,
} from 'lucide-react'

/* `guest` says whether a signed-out visitor can open this page. The sidebar
   drops guest-only hidden items; the public server endpoints behind them
   decide what, if anything, a guest actually gets back. Private pages are
   also blocked at the route level, so this field only tightens the sidebar;
   it is not a security gate. */
export const NAV_SECTIONS = [
  {
    key: 'main', title: 'nav.home', icon: Home,
    items: [
      { to: '/home',  icon: Home,     label: 'nav.home',  guest: true },
    ],
  },
  {
    key: 'community', title: 'nav.community', icon: ShoppingBag,
    items: [
      { to: '/market',   icon: Store,         label: 'nav.market',        guest: true },
      { to: '/tasks',    icon: Megaphone,     label: 'nav.tasks',         guest: true },
      { to: '/sublets',  icon: KeyRound,      label: 'nav.sublets',       guest: true },
      { to: '/fx',       icon: Banknote,      label: 'nav.fx',            guest: true },
    ],
  },
  {
    key: 'social', title: 'nav.social', icon: MessagesSquare,
    items: [
      { to: '/friends',  icon: UserRound,     label: 'nav.friends' },
      { to: '/groups',   icon: Users,         label: 'nav.groups' },
      { to: '/feedback', icon: MessageSquare, label: 'nav.messageBoard',  dockLabel: 'nav.dock.messageBoard', guest: true },
      { to: '/places',   icon: MapPin,        label: 'nav.places' },
    ],
  },
  /* `card` names the page's picture (public/fun/<card>.webp) and its line of
     text (nav.card.<card>) on the group's page. */
  {
    key: 'fun', title: 'nav.fun', icon: Clover,
    items: [
      {
        key: 'tests', to: '/fun/tests', icon: Brain, label: 'nav.tests',
        items: [
          { to: '/tarot', icon: Moon,     label: 'nav.tarot', card: 'tarot', guest: true },
          { to: '/bazi',  icon: Sparkles, label: 'nav.bazi',  card: 'bazi',  guest: true },
          { to: '/mbti',  icon: Brain,    label: 'nav.mbti',  card: 'mbti',  guest: true },
        ],
      },
      {
        key: 'games', to: '/fun/games', icon: Gamepad2, label: 'nav.games',
        items: [
          /* Pet is a horizon-only closed beta; mirror PET_CLOSED_BETA here and
             in App.jsx when opening it. Farm is open to every member. */
          { to: '/pet',               icon: Cat,    label: 'nav.pet',    card: 'pet', roleOnly: 'horizon' },
          { to: '/farm',              icon: Sprout, label: 'nav.farm',   card: 'farm' },
          { to: '/fun/gomoku-online', icon: Globe,  label: 'nav.gomoku', card: 'gomoku', dockLabel: 'nav.dock.gomoku' },
        ],
      },
      {
        key: 'party', to: '/fun/party', icon: PartyPopper, label: 'nav.party',
        items: [
          { to: '/fun/truth-or-dare', icon: Sparkles,     label: 'nav.truthOrDare', card: 'truth-or-dare', dockLabel: 'nav.dock.truthOrDare' },
          { to: '/fun/undercover',    icon: VenetianMask, label: 'nav.undercover',  card: 'undercover',    dockLabel: 'nav.dock.undercover' },
          { to: '/fun/cheese-thief',  icon: Rat,          label: 'nav.cheeseThief', card: 'cheese-thief',  dockLabel: 'nav.dock.cheeseThief' },
          { to: '/fun/poker',         icon: Spade,        label: 'nav.poker',       card: 'poker',         dockLabel: 'nav.dock.poker' },
        ],
      },
    ],
  },
  {
    key: 'toolkit', title: 'nav.toolkit', icon: Wrench,
    items: [
      { to: '/hormemo',    icon: ClipboardList, label: 'nav.memo' },
      { to: '/travel',     icon: Route,         label: 'nav.travel', dockLabel: 'nav.dock.travel', guest: true },
      { to: '/bill-split', icon: Receipt,       label: 'nav.billSplit',     feature: 'billSplit' },
    ],
  },
]

/** Every entry of the map in one list: a group, then its pages. */
export const NAV_ITEMS = NAV_SECTIONS.flatMap(s => s.items.flatMap(i => [i, ...(i.items || [])]))

/* Settings is not a section: the sidebar pins it in the footer under the
   scrollable map, and the avatar in the topbar opens the same page. It also
   holds the public profile link, the admin links and Log Out. Signed-in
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
  return NAV_ITEMS.find(i => i.to === path)?.icon || null
}

/** Every route that has a page title, for the checks. */
export const TITLED_ROUTES = [
  ...NAV_ITEMS.map(i => i.to).filter(to => to !== '/home' && to !== '/hormemo'),
  SETTINGS_ITEM.to,
  ...Object.keys(EXTRA_PAGE_ICONS),
]
