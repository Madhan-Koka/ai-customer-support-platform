# Technical Troubleshooting Guide

Last updated: 2026-10-01

## Login & Password Reset Issues
1. Confirm you are using the email address associated with your account.
2. Click **"Forgot Password"** on the login screen to receive a reset link (check spam/junk folders; links expire after 30 minutes).
3. If you see a "Too many failed attempts" error, your account is temporarily locked for **15 minutes** for security.
4. For SSO or two-factor authentication (2FA) lockouts, verify your device clock is synced automatically, or contact support with identity verification to reset 2FA.

## App Crashing or Slow Performance
1. Update the mobile or desktop app to the latest version.
2. Force-close the app and clear cached data (Settings > Storage > Clear Cache).
3. Ensure your operating system is up to date and you have at least 500 MB of free storage.
4. Restart your device and test on both Wi-Fi and cellular data to rule out network instability.
5. If the issue persists after a clean reinstall, include your device model, OS version, and app version when contacting support so engineering can review the crash logs.

## Checkout & Payment Errors
- **Card Declined:** Verify billing ZIP/postal code, expiration date, CVV, and available funds. Some banks block first-time online purchases until confirmed via SMS.
- **Duplicate Pending Charge:** A temporary authorization hold may appear if checkout timed out. Pending holds typically drop off automatically within 2–5 business days.
- **Promo Code Not Applying:** Confirm the code has not expired, meets minimum cart subtotal, and does not exclude sale items. Only one promo code can be used per order.

## API & Webhook Integration Errors (Business Accounts)
- **401 Unauthorized:** Rotate or verify your `API_KEY` header and ensure the key has not been revoked.
- **429 Too Many Requests:** Implement exponential backoff; standard plans allow 60 requests/minute and enterprise plans allow 600 requests/minute.
- **5xx Server Errors:** Check the live status page. If a widespread outage is confirmed, our SRE team is already investigating and retries will succeed automatically once restored.

## Escalating Persistent Bugs
When basic troubleshooting does not resolve a technical outage, security alert, or recurring crash affecting multiple users, request escalation to a Tier 2 technical engineer with your session ID and error screenshot/code.
