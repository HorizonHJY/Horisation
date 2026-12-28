# Seasonal arch verification

- Frontend 464/464 including login handoff, i18n shadow clean, production build passed with a chunk-size warning.
- Python public pages 59/59. Both suites cover the same 27 Chicago boundary, holiday and query cases.
- Headless Chromium 158, mock APIs/socket, badge service worker stubbed for the holiday check and blocked for the arch check. Holiday UI 38/38. Seasonal UI 16 placement/width checks plus registration, none, two holidays, redirect and fresh-context handoff. Simulated visibility changes, reduced motion, click targeting and chunk selection. Login widths 64/96 px. Menu 40 px high, three animated elements.
- Five cards at 1200×630. Pixel differences confined to the arch region. See PR artifacts for screenshots and recordings.
- Token lint 0 P1, 44 P2 artwork colour literals. The original arch uses the existing token. Per the holiday drawing convention, illustration colours stay local.
- GPT-6.2 Astra (code, Python and security) and GPT-6.2 Sol (frontend) independently reviewed and returned SHIP after the local next preview fix and restoring icons/fonts to the evidence workflow. No native Safari 14, physical iPhone, live WeChat crawler or production verification. Horizon approval pending.
