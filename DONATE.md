# Donate to MeowAI ♥

MeowAI is free, MIT-licensed, and stays that way. Donations pay for Apple Developer notarization, test hardware, model-download bandwidth, and time spent on the Stream Engine and agent tools.

The landing page has the same options with one-click copy buttons: **https://ozrite.github.io/meowai/#donate**

## GitHub Sponsors (muted for now)
Not linked on the landing page while the sponsor profile is inactive — `github.com/sponsors/ozrite` redirects to a regular profile, not a live Sponsors page. Crypto below is live today. When you activate GitHub Sponsors (own Stripe Connect account, or a fiscal host at signup):
1. Put the URL (e.g. `https://github.com/sponsors/ozrite`) into `githubSponsors` in `site/donate.json` and redeploy — the landing page swaps the pending note for a live button.
2. Uncomment `github:` in `.github/FUNDING.yml`.

## Buy Me a Coffee
Not live yet. The planned handle is `buymeacoffee.com/ozrite` — this page is intentionally **not linked** until the account exists. (Want it enabled? Create the page and uncomment the line in `.github/FUNDING.yml` + fill `buymeacoffee` in `site/donate.json`.)

## Crypto wallets
Every address shows its coin, network, and full address together. **Send only on the listed network** — crypto sent on the wrong chain is usually unrecoverable. Verify the address character-by-character before sending. Always check this file in the **published GitHub repository** (not a screenshot, DM, or copied message).

| Coin | Network(s) | Address |
| --- | --- | --- |
| **BTC** (primary) | Bitcoin · native bech32 | `bc1qlhjngl4q2ccs8cxx6hcgp2mjx47efdhaxnwmt3` |
| **EVM** | Ethereum, BNB Smart Chain, Polygon, Arbitrum, Optimism, Base, Aurora | `0x6d49Fc067cD324315F9A9812ba88E7f839ec47A3` |
| **LTC** | Litecoin · P2PKH | `LM7NsMfvMStskgjMFBVMQHzCC7EUZkcG1o` |
| **DOGE** | Dogecoin · P2PKH | `D6G9iqYpodKe87MgYqmWhDVTFLxAyzsFSj` |
| **TRON** | Tron / TRC-20 | `TRz7P8GQMDs4Qhvk8ybUx28rceYA8uYnEY` |
| **SOL** | Solana payout | `gXpG5kQG6eqyo3Nb5D6mQrkD2H8VLCfQijJPZ2TtK15` |

> USDT / USDC: use the EVM address for ERC-20 / BEP-20 and the Solana address for SPL transfers; Tron TRC-20 goes to the TRON address above. Memo/tag-based chains are not listed.
>
> These wallets are also served in `site/donate.json` for the landing page. To add Ko-fi, Patreon, PayPal, Open Collective, or Polar, add the URL under `site/donate.json` — the landing page renders buttons automatically (HTTPS only).

## Free ways to help
- ⭐ Star the repo and share it with someone who has a laptop and no API budget.
- 🐛 Report reproducible bugs with `meowai doctor` output (see [SECURITY.md](SECURITY.md) for anything sensitive).
- 🔧 Contribute code, docs, themes, or a model preset — see [CONTRIBUTING.md](CONTRIBUTING.md).
- 📣 Tell us what ran well on your hardware so the Fit Engine gets better.

Thank you for keeping local AI open. 🐾
