import React, { createContext, useContext, useState, useEffect, useLayoutEffect, useCallback, useRef } from 'react'
import { BrowserRouter, Routes, Route, Navigate, useLocation, useNavigate, useParams } from 'react-router-dom'

import { api, setLoginRequiredHandler } from './api'
import { syncSettings, useSetting } from './lib/displaySettings'
import { setUnread as setPwaBadge } from './pwa/badgeClient'

import Layout from './components/Layout'
import HandLoader from './components/HandLoader'
import { LoadingProvider } from './components/LoadingOverlay'
import EnvRibbon from './components/EnvRibbon'
import UpdatePrompt from './components/UpdatePrompt'
import SocketProvider, { useSocket } from './components/SocketProvider'
import { canAccess } from './features'
import { isNativeApp } from './lib/platform'
import { LangProvider, useI18n } from './i18n'
import Login from './pages/Login'
import Register from './pages/Register'
import Legal from './pages/Legal'
import ConsentGate from './components/ConsentGate'
import AiConsent from './components/AiConsent'
import Home from './pages/Home'
import Hormemo from './pages/Hormemo'
import Profile from './pages/Profile'
import AdminUsers from './pages/AdminUsers'
import SystemManagement from './pages/SystemManagement'
import FunGroup from './pages/FunGroup'
import OnlineGomoku from './pages/fun/OnlineGomoku'
import CatPuzzle from './pages/fun/CatPuzzle'
import Market from './pages/Market'
import MarketSwipe from './pages/MarketSwipe'
import Sublets from './pages/Sublets'
import Fx from './pages/Fx'
import Feedback from './pages/Feedback'
import Friends from './pages/Friends'
import Places from './pages/Places'
import UserProfile from './pages/UserProfile'
import TravelPlanner from './pages/TravelPlanner'
import TravelGuide from './pages/TravelGuide'
import TravelGuides from './pages/TravelGuides'
import TravelJournal from './pages/TravelJournal'
import BillSplit from './pages/BillSplit'
import Tasks from './pages/Tasks'
import Tarot from './pages/Tarot'
import TarotHistory from './pages/TarotHistory'
import TarotDeck from './pages/TarotDeck'
import Bazi from './pages/Bazi'
import Mbti from './pages/Mbti'
import Pet from './pages/Pet'
import Farm from './pages/Farm'
const TruthOrDare = React.lazy(() => import('./pages/TruthOrDare'))
import Undercover from './pages/Undercover'
import CheeseThief from './pages/CheeseThief'
import CatKing from './pages/CatKing'
import Poker from './pages/Poker'

const WeatherPreview = import.meta.env.DEV ? React.lazy(() => import('./pages/dev/WeatherPreview')) : null
const FarmPreview = import.meta.env.DEV ? React.lazy(() => import('./pages/dev/FarmPreview')) : null

// ── Theme Context ────────────────────────────────────────────────
export const ThemeContext = createContext(null)
export const useTheme = () => useContext(ThemeContext)

const darkQuery = () => window.matchMedia('(prefers-color-scheme: dark)')

function ThemeProvider({ children }) {
  const [theme, setTheme] = useSetting('theme')
  const [deviceDark, setDeviceDark] = useState(() => darkQuery().matches)
  const isDark = theme === 'system' ? deviceDark : theme === 'dark'

  useEffect(() => {
    const query = darkQuery()
    const onChange = (e) => setDeviceDark(e.matches)
    query.addEventListener('change', onChange)
    return () => query.removeEventListener('change', onChange)
  }, [])

  useEffect(() => {
    const t = isDark ? 'dark' : 'light'
    document.documentElement.setAttribute('data-theme', t)
    document.documentElement.setAttribute('data-bs-theme', t)
    // Keep the browser UI (address bar / status bar) in step with the page,
    // otherwise dark pages keep a stark white chrome. Values match --bg above.
    const meta = document.querySelector('meta[name="theme-color"]')
    if (meta) meta.setAttribute('content', isDark ? '#0f172a' : '#ffffff')
  }, [isDark])

  return (
    <ThemeContext.Provider value={{ theme, setTheme, isDark }}>
      {children}
    </ThemeContext.Provider>
  )
}

// ── Notifications Context ────────────────────────────────────────
/* Everything that can put a badge or a banner in front of you: unread private
   messages, pending friend requests, and pending contact requests. It lives
   above the router so it stays correct on every page, is fed by the global
   socket, and re-syncs from one snapshot endpoint whenever that socket
   connects — a reconnect repairs the state instead of leaving it stale. */
export const NotificationsContext = createContext(null)
export const useNotifications = () => useContext(NotificationsContext)


/* Snapshot fallback. Socket events are the fast path; this only exists to
   catch anything missed while the tab was suspended or offline, so it is
   deliberately slow — it used to run every 30s and was the *only* path. */
const SNAPSHOT_INTERVAL_MS = 5 * 60 * 1000

function NotificationsProvider({ children }) {
  const { user } = useAuth()
  const { socket } = useSocket()
  const location = useLocation()
  const [unreadMap, setUnreadMap]           = useState({})
  const [groupUnread, setGroupUnread]       = useState({})   // group id -> count
  const [friendRequests, setFriendRequests] = useState([])
  const [contactRequests, setContactRequests] = useState([])
  const [groupRequests, setGroupRequests]   = useState([])   // people asking to join a group you own
  // New-listing counter for the sidebar Market item. Reset on login/logout
  // and whenever the viewer actually visits /market (see clearMarketNew).
  const [marketNew, setMarketNew]           = useState(0)
  const [pendingDeals, setPendingDeals] = useState([])   // my deals without my review

  // The viewer's current path, read inside the socket handler so it never
  // sees a stale value: a listing that lands while the user is on /market
  // must not bump the count.
  const onMarketRef = React.useRef(false)
  useEffect(() => {
    onMarketRef.current = (location?.pathname || '').startsWith('/market')
  }, [location?.pathname])

  const refreshMarketNew = useCallback(async () => {
    if (!user) return
    const d = await api.get('/api/market/new-count')
    if (!d.ok) return
    setMarketNew(Number(d.count) || 0)
  }, [user])

  useEffect(() => {
    try { localStorage.removeItem('archbay.market.seen') } catch { /* storage unavailable */ }
  }, [])

  /** Visiting Market advances the shared watermark on every device. */
  const clearMarketNew = useCallback(() => {
    setMarketNew(0)
    if (user) api.post('/api/market/seen')
  }, [user])

  const refresh = useCallback(async () => {
    if (!user) return
    const d = await api.get('/api/friends/notifications')
    if (!d.ok) return
    setUnreadMap(d.unread?.by_friend || {})
    setGroupUnread({ ...d.unread?.by_group, [window.__hzActiveGroup]: 0 })
    setFriendRequests(d.friend_requests || [])
    setContactRequests(d.contact_requests || [])
    setGroupRequests(d.group_requests || [])
  }, [user])

  const refreshPendingReviews = useCallback(async () => {
    if (!user) { setPendingDeals([]); return }
    const d = await api.get('/api/market/deals/pending')
    if (d.ok) setPendingDeals(d.deals || [])
  }, [user])

  useEffect(() => {
    if (!user) {
      setUnreadMap({}); setFriendRequests([]); setContactRequests([])
      setGroupUnread({}); setGroupRequests([])
      setMarketNew(0)
      setPendingDeals([])
      return
    }
    refresh()
    refreshMarketNew()
    refreshPendingReviews()
    const id = setInterval(() => { refresh(); refreshMarketNew(); refreshPendingReviews() }, SNAPSHOT_INTERVAL_MS)

    /* Browsers throttle and eventually suspend sockets in a background tab —
       phones especially — so events can be missed while you are away and the
       badge goes quietly stale. Re-syncing the moment the tab comes back is
       what stops that needing a manual refresh; the slow timer alone would
       leave it wrong for minutes. */
    const onVisible = () => {
      if (document.visibilityState === 'visible') { refresh(); refreshMarketNew(); refreshPendingReviews() }
    }
    document.addEventListener('visibilitychange', onVisible)
    window.addEventListener('focus', onVisible)

    return () => {
      clearInterval(id)
      document.removeEventListener('visibilitychange', onVisible)
      window.removeEventListener('focus', onVisible)
    }
  }, [user, refresh, refreshMarketNew, refreshPendingReviews])

  // Live updates. Registered here rather than on a page so they arrive
  // wherever the user happens to be.
  useEffect(() => {
    if (!socket || !user) return

    const onConnect = () => { refresh(); refreshMarketNew() }   // re-sync after any (re)connect
    // io() starts connecting immediately, so the first 'connect' can fire
    // before this listener exists. Catch that case explicitly.
    if (socket.connected) onConnect()
    const onFriendRequest  = (req) => setFriendRequests(prev =>
      prev.some(r => r.id === req.id) ? prev : [req, ...prev])
    const onContactRequest = (req) => setContactRequests(prev =>
      prev.some(r => r.id === req.id) ? prev : [req, ...prev])
    const onContactResolved = ({ id }) => setContactRequests(prev =>
      prev.filter(r => r.id !== id))
    const onChatMessage = (msg) => {
      if (!msg || msg.sender === user.username) return
      // The open conversation clears itself; anything else becomes a badge.
      if (window.__hzActiveChatWith === msg.sender) return
      setUnreadMap(prev => ({ ...prev, [msg.sender]: (prev[msg.sender] || 0) + 1 }))
    }
    // A recalled message no longer counts as unread.
    const onChatUpdate = (msg) => { if (msg.deleted_at) refresh() }
    const onGroupMessage = (msg) => {
      // Ask instead of adding one: the writer may be someone this user has hidden.
      if (window.__hzActiveGroup !== msg.group_id) refresh()
    }
    const onFriendAccepted = () => refresh()
    const onMarketNew = (payload) => {
      // Server already filters out the seller, but keep a client-side guard
      // for the case where multiple tabs of the same user are open and the
      // seller's own tab somehow receives the fan-out.
      if (!payload || payload.seller === user.username) return
      if (onMarketRef.current) { clearMarketNew(); return }
      setMarketNew(n => n + 1)
    }

    socket.on('connect', onConnect)
    socket.on('friend_request_incoming', onFriendRequest)
    socket.on('contact_request_incoming', onContactRequest)
    socket.on('contact_request_resolved', onContactResolved)
    socket.on('chat_message', onChatMessage)
    socket.on('chat_message_update', onChatUpdate)
    socket.on('group_message', onGroupMessage)
    socket.on('group_added', refresh)
    socket.on('group_join_request', refresh)
    socket.on('friend_accepted', onFriendAccepted)
    const onDealReviewPending = () => { refreshPendingReviews() }
    const onMarketSeen = () => setMarketNew(0)
    socket.on('market_seen', onMarketSeen)
    socket.on('market_listing_new', onMarketNew)
    socket.on('deal_review_pending', onDealReviewPending)

    return () => {
      socket.off('connect', onConnect)
      socket.off('friend_request_incoming', onFriendRequest)
      socket.off('contact_request_incoming', onContactRequest)
      socket.off('contact_request_resolved', onContactResolved)
      socket.off('chat_message', onChatMessage)
      socket.off('chat_message_update', onChatUpdate)
      socket.off('group_message', onGroupMessage)
      socket.off('group_added', refresh)
      socket.off('group_join_request', refresh)
      socket.off('friend_accepted', onFriendAccepted)
      socket.off('market_seen', onMarketSeen)
      socket.off('market_listing_new', onMarketNew)
      socket.off('deal_review_pending', onDealReviewPending)
    }
  }, [socket, user, refresh, refreshMarketNew, clearMarketNew, refreshPendingReviews])

  const clearUnread = useCallback((username) => {
    setUnreadMap(prev => { const n = { ...prev }; delete n[username]; return n })
  }, [])

  const clearGroupUnread = useCallback((id) => {
    setGroupUnread(prev => { const n = { ...prev }; delete n[id]; return n })
  }, [])

  const bumpUnread = useCallback((username) => {
    setUnreadMap(prev => ({ ...prev, [username]: (prev[username] || 0) + 1 }))
  }, [])

  /** Drop a contact request locally, right after answering it. */
  const dismissContactRequest = useCallback((id) => {
    setContactRequests(prev => prev.filter(r => r.id !== id))
  }, [])

  const dismissFriendRequest = useCallback((id) => {
    setFriendRequests(prev => prev.filter(r => r.id !== id))
  }, [])

  const dismissGroupRequest = useCallback((id) => {
    setGroupRequests(prev => prev.filter(r => r.id !== id))
  }, [])

  /** The pending contact request from one person, if there is one. */
  const contactRequestFrom = useCallback(
    (username) => contactRequests.find(r => r.from_user === username) || null,
    [contactRequests])

  const total = [...Object.values(unreadMap), ...Object.values(groupUnread)].reduce((a, b) => a + b, 0)
  // What the sidebar shows: messages you have not read plus people waiting on
  // an answer from you. A contact request is not added: it came as a message
  // in the chat, and that is where it counts.
  const badgeTotal = total + friendRequests.length + groupRequests.length

  // Mirror the in-app badge to the OS app icon when installed as a PWA.
  // No-op in a browser tab on platforms that don't honor the Badging API.
  useEffect(() => { setPwaBadge(badgeTotal) }, [badgeTotal])

  return (
    <NotificationsContext.Provider value={{
      unreadMap, groupUnread, total, badgeTotal,
      friendRequests, contactRequests, groupRequests,
      marketNew, clearMarketNew,
      pendingDeals, refreshPendingReviews,
      refresh, clearUnread, bumpUnread, clearGroupUnread,
      dismissContactRequest, dismissFriendRequest, dismissGroupRequest, contactRequestFrom,
    }}>
      {children}
    </NotificationsContext.Provider>
  )
}

// ── Auth Context ────────────────────────────────────────────────
export const AuthContext = createContext(null)
export const useAuth = () => useContext(AuthContext)

export function useFeature(feature) {
  const { user } = useContext(AuthContext) ?? {}
  return canAccess(user?.role, feature)
}

/* A guest is a visitor who said "continue as guest" at /login. They can see
   the public pages — Home, Market, Message Board, Tasks, Tarot, BaZi — and
   anything else the server returns to a logged-out request. Trying to use
   something gated (post, like, chat, cast a chart) pops the sign-up prompt.
   The flag lives in localStorage so a reload stays in guest mode. */
const GUEST_KEY = 'archbay.guest'

function AuthProvider({ children }) {
  const [user, setUser]       = useState(null)
  const [loading, setLoading] = useState(true)
  const [guest, setGuest]     = useState(() => {
    try { return localStorage.getItem(GUEST_KEY) === '1' } catch { return false }
  })
  const [signUpPrompt, setSignUpPrompt] = useState(null) // { action: '...' } | null
  // Reported by check-session whether or not anyone is signed in, so the
  // local-instance marker is already correct on the login page.
  const [backendLocal, setBackendLocal] = useState(false)
  // The holiday theme Horizon set for the whole site; 'auto' = by the calendar.
  const [siteTheme, setSiteTheme] = useState('auto')

  useEffect(() => {
    api.get('/api/auth/check-session')
      .then(data => {
        if (data.ok && data.logged_in) {
          setUser(data.user)
          // Signing in clears any lingering guest flag.
          try { localStorage.removeItem(GUEST_KEY) } catch { /* private mode */ }
          setGuest(false)
        }
        setBackendLocal(Boolean(data.local_dev))
        setSiteTheme(data.site_theme || 'auto')
      })
      .finally(() => setLoading(false))
  }, [])

  // Appearance, temperature unit and the cat's roaming follow the account. Keyed on the values,
  // not the object: pages put a copy of `user` back (Profile), and that must
  // not undo a choice made since. Before paint, so no flash of the old look.
  useLayoutEffect(() => { syncSettings(user) }, [user?.username, user?.theme, user?.temp_unit, user?.pet_roam])

  const login = (userData) => {
    setUser(userData)
    try { localStorage.removeItem(GUEST_KEY) } catch { /* private mode */ }
    setGuest(false)
  }
  const logout = () => {
    // Drop the prompt and the user first: pages still mounted fire their own
    // requests as the session ends, and those 401s must not surface as a
    // "join us" ask to someone who just signed out on purpose.
    setSignUpPrompt(null)
    setUser(null)
    api.post('/api/auth/logout').catch(() => {})
  }
  const continueAsGuest = useCallback(() => {
    try { localStorage.setItem(GUEST_KEY, '1') } catch { /* private mode */ }
    setGuest(true)
  }, [])
  /* `action` is a short noun the modal names in its sentence
     ("to post, you need an account"); it is UI copy, not a permission check.
     `next` is where signing in or registering from the prompt lands. */
  const requireAuth = useCallback((action, next) => {
    if (user) return true
    setSignUpPrompt({ action: action || null, next })
    return false
  }, [user])
  const dismissSignUpPrompt = useCallback(() => setSignUpPrompt(null), [])

  // Any 401 LOGIN_REQUIRED needs a different answer per state, otherwise a
  // deliberate logout reads as a stranger asking to join:
  //   guest         → the sign-up prompt (they tried a member action)
  //   signed in     → the session expired; ask them to sign in again
  //   signed out    → say nothing; the route guards already bounce them
  // The handler is registered once, so it reads live state through a ref.
  const authStateRef = useRef({ user: null, guest: false })
  authStateRef.current = { user, guest }

  useEffect(() => {
    setLoginRequiredHandler((path) => {
      // Ending a session is not a request for a new one, and the initial
      // check is what tells us whether anyone is here at all.
      if (path === '/api/auth/logout' || path === '/api/auth/check-session') return
      const { user: currentUser, guest: isGuest } = authStateRef.current
      if (currentUser) { setSignUpPrompt({ action: null, expired: true }); return }
      if (isGuest) setSignUpPrompt({ action: null })
    })
    return () => setLoginRequiredHandler(null)
  }, [])

  if (loading) return <HandLoader fullPage />

  return (
    <AuthContext.Provider value={{
      user, login, logout,
      guest, continueAsGuest,
      requireAuth, signUpPrompt, dismissSignUpPrompt,
      siteTheme, setSiteTheme,
    }}>
      <LangProvider user={user} updateUser={setUser}>
        <EnvRibbon backendLocal={backendLocal} />
        {children}
      </LangProvider>
    </AuthContext.Provider>
  )
}

// ── Route Guards ─────────────────────────────────────────────────
/* The private pages — Memo, Travel, Bill Split, Chats, Profile,
   admin. A guest here bounces to /login. */
function PrivateRoute({ children }) {
  const { user } = useAuth()
  const location = useLocation()
  if (!user) {
    // The destination rides in the URL, not only in router state: an in-app
    // browser (Instagram, WeChat) hands the visible /login link to an
    // external browser, and state.from does not survive that hand-off.
    const next = encodeURIComponent(location.pathname + location.search)
    return <Navigate to={`/login?next=${next}`} state={{ from: location }} replace />
  }
  return children
}

/* Groups live in Chats now. Old links and push notifications (/groups?g=…)
   land there with the same group open. */
function ToChat() {
  return <Navigate to={`/friends${useLocation().search}`} replace />
}

/* The public pages — Home, Market, Message Board, Tasks, Tarot, BaZi — plus
   the shell around them. A signed-in user or a guest both get in; a bare
   visitor who has not yet picked goes to /login so they can decide. */
function PageRoute({ children }) {
  const { user, guest } = useAuth()
  const location = useLocation()
  if (!user && !guest) {
    const next = encodeURIComponent(location.pathname + location.search)
    return <Navigate to={`/login?next=${next}`} state={{ from: location }} replace />
  }
  return children
}

/* A guest has no trips of their own, so Travel opens on the public guides. */
function TravelRoute() {
  const { user, guest } = useAuth()
  const { search } = useLocation()
  if (!user && guest && !search) return <Navigate to="/travel/guides" replace />
  return <PrivateRoute><TravelPlanner /></PrivateRoute>
}

function PublicOnlyRoute({ children }) {
  const { user } = useAuth()
  const location = useLocation()
  if (user) {
    const next = new URLSearchParams(location.search).get('next')
    return <Navigate to={next || '/home'} replace />
  }
  return children
}

function WebOnlyRoute({ children }) {
  return isNativeApp() ? <Navigate to="/home" replace /> : children
}

/* A link to one shared thing (?join=…) opens for whoever it was given to: an
   invite card must not send a friend without the feature back to Home. */
function FeatureRoute({ feature, children }) {
  const allowed = useFeature(feature)
  const invited = new URLSearchParams(useLocation().search).get('join')
  if (!allowed && !invited) return <Navigate to="/home" replace />
  return children
}

function TravelShareRedirect() {
  const { planId } = useParams()
  // The server renders the crawler card for /t/<id>; a person's browser lands
  // here, and the planner already knows how to open ?join=<id>.
  return <Navigate to={`/travel?join=${planId}`} replace />
}

/* Both of these need the signed-in user, so they sit inside AuthProvider.
   The socket is created only while someone is signed in, and notifications
   sit inside it because they are fed by its events. */
function SessionProviders({ children }) {
  const { user } = useAuth()
  return (
    <SocketProvider enabled={Boolean(user)}>
      <LoadingProvider>
        <NotificationsProvider>{children}</NotificationsProvider>
      </LoadingProvider>
    </SocketProvider>
  )
}

/* Pops when a guest tries to use something gated. Lives above the router so
   it never leaves with navigation; the text names what the visitor was
   trying to do, so the ask reads like a next step rather than a wall. */
function SignUpPrompt() {
  const { t } = useI18n()
  const { signUpPrompt, dismissSignUpPrompt, logout } = useAuth()
  const navigate = useNavigate()
  if (!signUpPrompt) return null
  const expired = Boolean(signUpPrompt.expired)
  // An expired session still has the old `user` in memory. Clearing it before
  // navigating is what lets PublicOnlyRoute actually render /login instead of
  // bouncing straight back to /home.
  const go = (path) => {
    dismissSignUpPrompt()
    if (expired) logout()
    navigate(signUpPrompt.next ? `${path}?next=${encodeURIComponent(signUpPrompt.next)}` : path)
  }
  return (
    <div
      className="guest-prompt-backdrop"
      role="presentation"
      onClick={dismissSignUpPrompt}
    >
      <div
        className="guest-prompt"
        role="dialog"
        aria-modal="true"
        aria-labelledby="guest-prompt-title"
        onClick={(e) => e.stopPropagation()}
      >
        <h3 id="guest-prompt-title" className="guest-prompt__title">
          {expired ? t('auth.sessionExpired') : t('auth.join')}
        </h3>
        <p className="guest-prompt__body">
          {expired
            ? t('auth.sessionExpiredBody')
            : signUpPrompt.action
              ? t('auth.joinBodyAction', { action: signUpPrompt.action })
              : t('auth.joinBody')}
        </p>
        <div className="guest-prompt__actions">
          {!expired && (
            <button type="button" className="btn btn-primary" onClick={() => go('/register')}>
              {t('auth.register')}
            </button>
          )}
          <button type="button" className="btn btn-outline-secondary" onClick={() => go('/login')}>
            {expired ? t('auth.signInAgain') : t('auth.haveAccountSignIn')}
          </button>
          <button type="button" className="btn btn-link" onClick={dismissSignUpPrompt}>
            {t('auth.keepBrowsing')}
          </button>
        </div>
      </div>
    </div>
  )
}

// ── App ───────────────────────────────────────────────────────────
export default function App() {
  return (
    <BrowserRouter>
      <UpdatePrompt />
      <ThemeProvider>
      <AuthProvider>
      <SignUpPrompt />
      <ConsentGate />
      <AiConsent />
      <SessionProviders>
        <Routes>
          <Route path="/login"    element={<PublicOnlyRoute><Login /></PublicOnlyRoute>} />
          <Route path="/register" element={<PublicOnlyRoute><Register /></PublicOnlyRoute>} />

          {/* A public /u/:username must survive even for a stranger who has not
             picked guest / sign-in yet; keep it outside PageRoute so there is
             no bounce, and let it sit inside Layout for the nav shell. */}
          <Route element={<Layout />}>
            <Route path="/u/:username" element={<UserProfile />} />
            <Route path="/terms" element={<Legal doc="terms" />} />
            <Route path="/privacy" element={<Legal doc="privacy" />} />
            <Route path="/travel/guides" element={<TravelGuides />} />
            <Route path="/travel/guides/:guideId" element={<TravelGuide />} />
          </Route>

          <Route element={<PageRoute><Layout /></PageRoute>}>
            <Route index element={<Navigate to="/home" replace />} />
            {/* Public: a guest can see these; a signed-in user owns the extras */}
            {import.meta.env.DEV && WeatherPreview && <Route path="/dev/weather-preview" element={<React.Suspense fallback={null}><WeatherPreview /></React.Suspense>} />}
            {import.meta.env.DEV && FarmPreview && <Route path="/dev/farm-preview" element={<React.Suspense fallback={null}><FarmPreview /></React.Suspense>} />}
            <Route path="/home"              element={<Home />} />
            {/* A listing and a seller are addressable, so they can be pasted
                into a group chat and survive a reload. All three render the
                same page; Market opens the matching overlay from the params. */}
            <Route path="/market"                    element={<Market />} />
            <Route path="/market/swipe"              element={<MarketSwipe />} />
            <Route path="/market/l/:listingId"       element={<Market />} />
            <Route path="/market/u/:sellerUsername"  element={<Market />} />
            <Route path="/sublets"                   element={<Sublets />} />
            <Route path="/fx"                        element={<Fx />} />
            <Route path="/feedback"          element={<Feedback />} />
            <Route path="/tasks"             element={<Tasks />} />
            <Route path="/tarot"             element={<Tarot />} />
            <Route path="/bazi"              element={<Bazi />} />
            <Route path="/mbti"              element={<Mbti />} />

            {/* Members only: these use the real auth guard */}
            <Route path="/hormemo/:view?"    element={<PrivateRoute><Hormemo /></PrivateRoute>} />
            <Route path="/profile"           element={<PrivateRoute><Profile /></PrivateRoute>} />
            <Route path="/admin"             element={<WebOnlyRoute><PrivateRoute><AdminUsers /></PrivateRoute></WebOnlyRoute>} />
            <Route path="/admin/system"      element={<WebOnlyRoute><PrivateRoute><SystemManagement /></PrivateRoute></WebOnlyRoute>} />
            <Route path="/fun/tests"         element={<FunGroup group="tests" />} />
            <Route path="/fun/games"         element={<PrivateRoute><FunGroup group="games" /></PrivateRoute>} />
            <Route path="/fun/party"         element={<PrivateRoute><FunGroup group="party" /></PrivateRoute>} />
            <Route path="/fun/gomoku-online" element={<PrivateRoute><OnlineGomoku /></PrivateRoute>} />
            <Route path="/fun/cat-puzzle"    element={<PrivateRoute><CatPuzzle /></PrivateRoute>} />
            <Route path="/fun/truth-or-dare" element={<PrivateRoute><React.Suspense fallback={null}><TruthOrDare /></React.Suspense></PrivateRoute>} />
            <Route path="/fun/undercover" element={<PrivateRoute><Undercover /></PrivateRoute>} />
            <Route path="/fun/cheese-thief" element={<PrivateRoute><CheeseThief /></PrivateRoute>} />
            <Route path="/fun/cat-king"     element={<PrivateRoute><CatKing /></PrivateRoute>} />
            <Route path="/fun/poker" element={<PrivateRoute><Poker /></PrivateRoute>} />
            <Route path="/friends"           element={<PrivateRoute><Friends /></PrivateRoute>} />
            <Route path="/groups"            element={<PrivateRoute><ToChat /></PrivateRoute>} />
            <Route path="/places"            element={<PrivateRoute><Places /></PrivateRoute>} />
            <Route path="/places/c/:section" element={<PrivateRoute><Places /></PrivateRoute>} />
            <Route path="/places/:placeId"   element={<PrivateRoute><Places /></PrivateRoute>} />
            <Route path="/travel"            element={<TravelRoute />} />
            <Route path="/t/:planId"          element={<PrivateRoute><TravelShareRedirect /></PrivateRoute>} />
            <Route path="/t/:planId/journal"  element={<PrivateRoute><TravelJournal /></PrivateRoute>} />
            <Route path="/bill-split"        element={<PrivateRoute><FeatureRoute feature="billSplit"><BillSplit /></FeatureRoute></PrivateRoute>} />
            <Route path="/tarot/history"     element={<PrivateRoute><TarotHistory /></PrivateRoute>} />
            <Route path="/tarot/deck"        element={<PrivateRoute><TarotDeck key="deck" /></PrivateRoute>} />
            <Route path="/tarot/album"       element={<PrivateRoute><TarotDeck key="album" album /></PrivateRoute>} />
            <Route path="/pet"               element={<PrivateRoute><Pet /></PrivateRoute>} />
            <Route path="/farm"              element={<PrivateRoute><Farm /></PrivateRoute>} />
          </Route>

          <Route path="*" element={<Navigate to="/home" replace />} />
        </Routes>
      </SessionProviders>
      </AuthProvider>
      </ThemeProvider>
    </BrowserRouter>
  )
}
