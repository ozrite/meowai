# CI workflow templates

GitHub rejects pushes containing files under `.github/workflows/` unless the token used has the
`workflow` scope. The repository was published with a token that lacked it, so the workflows are
kept here as templates.

To enable automatic CI (Rust tests, web typecheck/build, script checks):

```bash
gh auth refresh -h github.com -s workflow
mkdir -p .github/workflows
cp docs/ci/ci.yml docs/ci/pages.yml .github/workflows/
git rm -r docs/ci && git add .github/workflows && git commit -m "ci: enable GitHub Actions workflows"
git push
```

Until then, run the same checks locally:

```bash
cargo test --workspace
npm run typecheck && npm run build
bash -n scripts/meowai scripts/bootstrap-llama.sh scripts/build-desktop.sh scripts/deploy-pages.sh
```

Note: the landing page does **not** depend on Actions — `./scripts/deploy-pages.sh` publishes `site/`
to the `gh-pages` branch, which GitHub Pages serves directly (legacy build).
