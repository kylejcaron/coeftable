<a id="v0.16.0"></a>
# [v0.16.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.16.0) - 2026-12-23

<!-- Release notes generated using configuration in .github/release.yml at v0.16.0 -->

## Upgrading from v0.15.0

Code written for v0.15.0 should keep working, but some reports will look different:

- **Driver trees are greyer.** A part is now coloured only when its change stands out from its usual drift, so some real but small or gradual changes also turn grey. This matters most over long windows and with 3 or 4 periods. The numbers don't change. ([#84](https://github.com/kylejcaron/coeftable/issues/84))
- **Driver trees can gain an "Unattributed" card** when the parts don't quite add up to the total, usually because they were rounded. ([#81](https://github.com/kylejcaron/coeftable/issues/81))
- **`level_fmt` on driver trees now also formats the large number on each card.** Text longer than about 23 characters raises an error, because it can't fit. ([#77](https://github.com/kylejcaron/coeftable/issues/77))
- **A typo in a marker's `layer`, `axis` or `dash` now raises an error.** Before, the marker silently went missing. ([#81](https://github.com/kylejcaron/coeftable/issues/81))
- **Plots with `%`, capitals, or Chinese, Japanese or Korean text can shift by a few pixels**, and legends show long names in full when they fit. ([#82](https://github.com/kylejcaron/coeftable/issues/82), [#85](https://github.com/kylejcaron/coeftable/issues/85))
- **great_tables 2 is not allowed yet.** Versions from 0.22 up to 2 are supported. ([#80](https://github.com/kylejcaron/coeftable/issues/80))

## What's Changed
### New Features
* feat: add waterfall plots by [@kylejcaron](https://github.com/kylejcaron) in [#74](https://github.com/kylejcaron/coeftable/pull/74)
* feat: draw waterfalls and driver trees from dataframes by [@kylejcaron](https://github.com/kylejcaron) in [#76](https://github.com/kylejcaron/coeftable/pull/76)
* feat: match waterfall tooltip values by name by [@kylejcaron](https://github.com/kylejcaron) in [#78](https://github.com/kylejcaron/coeftable/pull/78)
* feat: draw trends and sparklines from dataframes and dates by [@kylejcaron](https://github.com/kylejcaron) in [#79](https://github.com/kylejcaron/coeftable/pull/79)
* feat: let standalone sparklines draw their own axis and legend by [@kylejcaron](https://github.com/kylejcaron) in [#82](https://github.com/kylejcaron/coeftable/pull/82)
* feat: compare several waterfalls on one axis by [@kylejcaron](https://github.com/kylejcaron) in [#83](https://github.com/kylejcaron/coeftable/pull/83)
### Bug Fixes
* fix: show small levels and per-metric formats on driver-tree cards by [@kylejcaron](https://github.com/kylejcaron) in [#77](https://github.com/kylejcaron/coeftable/pull/77)
* fix: show small driver-tree gaps, refuse marker typos, and other small fixes by [@kylejcaron](https://github.com/kylejcaron) in [#81](https://github.com/kylejcaron/coeftable/pull/81)
* fix: stop driver trees colouring drift as a change by [@kylejcaron](https://github.com/kylejcaron) in [#84](https://github.com/kylejcaron/coeftable/pull/84)
* fix: stop wide labels from being cut off or overlapping in plots by [@kylejcaron](https://github.com/kylejcaron) in [#85](https://github.com/kylejcaron/coeftable/pull/85)
### Maintenance
* Update changelog for v0.15.0 by [@github-actions](https://github.com/github-actions)[bot] in [#72](https://github.com/kylejcaron/coeftable/pull/72)
* ci: install locked dependencies in test sessions by [@kylejcaron](https://github.com/kylejcaron) in [#75](https://github.com/kylejcaron/coeftable/pull/75)
* build: test against current great-tables and ty, and tighten CI by [@kylejcaron](https://github.com/kylejcaron) in [#80](https://github.com/kylejcaron/coeftable/pull/80)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.15.0...v0.16.0


[Changes][v0.16.0]


<a id="v0.15.0"></a>
# [v0.15.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.15.0) - 2026-11-17

<!-- Release notes generated using configuration in .github/release.yml at v0.15.0 -->

## What's Changed
### New Features
* feat: add quantile dotplots to forest tables and cards by [@kylejcaron](https://github.com/kylejcaron) in [#71](https://github.com/kylejcaron/coeftable/pull/71)
### Maintenance
* Update changelog for v0.14.0 by [@github-actions](https://github.com/github-actions)[bot] in [#70](https://github.com/kylejcaron/coeftable/pull/70)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.14.0...v0.15.0

[Changes][v0.15.0]


<a id="v0.14.0"></a>
# [v0.14.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.14.0) - 2026-11-15

<!-- Release notes generated using configuration in .github/release.yml at v0.14.0 -->

## What's Changed
### New Features
* Add opt-in plot value inspection by [@kylejcaron](https://github.com/kylejcaron) in [#69](https://github.com/kylejcaron/coeftable/pull/69)
### Bug Fixes
* Update filelock and virtualenv to patched releases by [@dependabot](https://github.com/dependabot)[bot] in [#68](https://github.com/kylejcaron/coeftable/pull/68)
### Maintenance
* Update changelog for v0.13.1 by [@github-actions](https://github.com/github-actions)[bot] in [#65](https://github.com/kylejcaron/coeftable/pull/65)

## New Contributors
* [@dependabot](https://github.com/dependabot)[bot] made their first contribution in [#68](https://github.com/kylejcaron/coeftable/pull/68)

**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.13.1...v0.14.0

[Changes][v0.14.0]


<a id="v0.13.1"></a>
# [v0.13.1](https://github.com/kylejcaron/coeftable/releases/tag/v0.13.1) - 2026-09-30

<!-- Release notes generated using configuration in .github/release.yml at v0.13.1 -->

## What's Changed
### Maintenance
* Update changelog for v0.13.0 by [@github-actions](https://github.com/github-actions)[bot] in [#63](https://github.com/kylejcaron/coeftable/pull/63)
* Neutralize unsafe Markdown targets in table labels by [@kylejcaron](https://github.com/kylejcaron) in [#64](https://github.com/kylejcaron/coeftable/pull/64)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.13.0...v0.13.1

[Changes][v0.13.1]


<a id="v0.13.0"></a>
# [v0.13.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.13.0) - 2026-09-28

<!-- Release notes generated using configuration in .github/release.yml at v0.13.0 -->

## What's Changed
### Maintenance
* Update changelog for v0.12.1 by [@github-actions](https://github.com/github-actions)[bot] in [#61](https://github.com/kylejcaron/coeftable/pull/61)
* Add visible y-axes to sparkline surfaces by [@kylejcaron](https://github.com/kylejcaron) in [#62](https://github.com/kylejcaron/coeftable/pull/62)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.12.1...v0.13.0

[Changes][v0.13.0]


<a id="v0.12.1"></a>
# [v0.12.1](https://github.com/kylejcaron/coeftable/releases/tag/v0.12.1) - 2026-09-24

<!-- Release notes generated using configuration in .github/release.yml at v0.12.1 -->

## What's Changed
### Maintenance
* Update changelog for v0.12.0 by [@github-actions](https://github.com/github-actions)[bot] in [#59](https://github.com/kylejcaron/coeftable/pull/59)
* Escape row and nest labels before markdown rendering by [@kylejcaron](https://github.com/kylejcaron) in [#60](https://github.com/kylejcaron/coeftable/pull/60)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.12.0...v0.12.1

[Changes][v0.12.1]


<a id="v0.12.0"></a>
# [v0.12.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.12.0) - 2026-09-13

<!-- Release notes generated using configuration in .github/release.yml at v0.12.0 -->

## What's Changed
### Maintenance
* Update changelog for v0.11.0 by [@github-actions](https://github.com/github-actions)[bot] in [#57](https://github.com/kylejcaron/coeftable/pull/57)
* Add cards in table cells by [@kylejcaron](https://github.com/kylejcaron) in [#58](https://github.com/kylejcaron/coeftable/pull/58)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.11.0...v0.12.0

[Changes][v0.12.0]


<a id="v0.11.0"></a>
# [v0.11.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.11.0) - 2026-09-13

<!-- Release notes generated using configuration in .github/release.yml at v0.11.0 -->

## What's Changed
### New Features
* Add product-flow reports  by [@kylejcaron](https://github.com/kylejcaron) in [#55](https://github.com/kylejcaron/coeftable/pull/55)
### Maintenance
* Update changelog for v0.10.0 by [@github-actions](https://github.com/github-actions)[bot] in [#54](https://github.com/kylejcaron/coeftable/pull/54)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.10.0...v0.11.0

[Changes][v0.11.0]


<a id="v0.10.0"></a>
# [v0.10.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.10.0) - 2026-08-28

<!-- Release notes generated using configuration in .github/release.yml at v0.10.0 -->

## What's Changed
### Maintenance
* Update changelog for v0.9.0 by [@github-actions](https://github.com/github-actions)[bot] in [#52](https://github.com/kylejcaron/coeftable/pull/52)
* Add causal and staged graph builders by [@kylejcaron](https://github.com/kylejcaron) in [#53](https://github.com/kylejcaron/coeftable/pull/53)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.9.0...v0.10.0

[Changes][v0.10.0]


<a id="v0.9.0"></a>
# [v0.9.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.9.0) - 2026-08-28

<!-- Release notes generated using configuration in .github/release.yml at v0.9.0 -->

## What's Changed
### New Features
* Infer the operator, allow signed terms, and state each card's own change by [@kylejcaron](https://github.com/kylejcaron) in [#51](https://github.com/kylejcaron/coeftable/pull/51)
### Maintenance
* Update changelog for v0.8.0 by [@github-actions](https://github.com/github-actions)[bot] in [#50](https://github.com/kylejcaron/coeftable/pull/50)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.8.0...v0.9.0

[Changes][v0.9.0]


<a id="v0.8.0"></a>
# [v0.8.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.8.0) - 2026-08-27

<!-- Release notes generated using configuration in .github/release.yml at v0.8.0 -->

## What's Changed
### New Features
* Label periods through one caller-supplied formatter by [@kylejcaron](https://github.com/kylejcaron) in [#49](https://github.com/kylejcaron/coeftable/pull/49)
### Maintenance
* Update changelog for v0.7.0 by [@github-actions](https://github.com/github-actions)[bot] in [#48](https://github.com/kylejcaron/coeftable/pull/48)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.7.0...v0.8.0

[Changes][v0.8.0]


<a id="v0.7.0"></a>
# [v0.7.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.7.0) - 2026-08-27

<!-- Release notes generated using configuration in .github/release.yml at v0.7.0 -->

## What's Changed
### New Features
* Generalize the shared-position proof for nested breakout switchers by [@kylejcaron](https://github.com/kylejcaron) in [#43](https://github.com/kylejcaron/coeftable/pull/43)
* Add DriverTree, a decomposition report with nested breakout switching by [@kylejcaron](https://github.com/kylejcaron) in [#44](https://github.com/kylejcaron/coeftable/pull/44)
### Maintenance
* Update changelog for v0.6.0 by [@github-actions](https://github.com/github-actions)[bot] in [#42](https://github.com/kylejcaron/coeftable/pull/42)
* Run CI on pull requests to any base branch by [@kylejcaron](https://github.com/kylejcaron) in [#46](https://github.com/kylejcaron/coeftable/pull/46)
* Judge additive decompositions at their endpoints too by [@kylejcaron](https://github.com/kylejcaron) in [#47](https://github.com/kylejcaron/coeftable/pull/47)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.6.0...v0.7.0

[Changes][v0.7.0]


<a id="v0.6.0"></a>
# [v0.6.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.6.0) - 2026-08-27

<!-- Release notes generated using configuration in .github/release.yml at v0.6.0 -->

## What's Changed
### New Features
* Add coeftable.plots public facade for SVG plot primitives by [@kylejcaron](https://github.com/kylejcaron) in [#35](https://github.com/kylejcaron/coeftable/pull/35)
* Add typed card adornment vocabulary and HTML rendering by [@kylejcaron](https://github.com/kylejcaron) in [#36](https://github.com/kylejcaron/coeftable/pull/36)
* Add exact card measurement engine (chrome geometry) by [@kylejcaron](https://github.com/kylejcaron) in [#37](https://github.com/kylejcaron/coeftable/pull/37)
* Add trend, interval, metric, diagnostics and event card regions by [@kylejcaron](https://github.com/kylejcaron) in [#38](https://github.com/kylejcaron/coeftable/pull/38)
* Add public Card and CardGrid entry points by [@kylejcaron](https://github.com/kylejcaron) in [#39](https://github.com/kylejcaron/coeftable/pull/39)
* Add the panel composition layer by [@kylejcaron](https://github.com/kylejcaron) in [#40](https://github.com/kylejcaron/coeftable/pull/40)
* Add the metric tree / driver-tree graph builder by [@kylejcaron](https://github.com/kylejcaron) in [#41](https://github.com/kylejcaron/coeftable/pull/41)
### Maintenance
* Update changelog for v0.5.0 by [@github-actions](https://github.com/github-actions)[bot] in [#34](https://github.com/kylejcaron/coeftable/pull/34)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.5.0...v0.6.0

[Changes][v0.6.0]


<a id="v0.5.0"></a>
# [v0.5.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.5.0) - 2026-08-19

<!-- Release notes generated using configuration in .github/release.yml at v0.5.0 -->

## What's Changed
### Maintenance
* Update changelog for v0.4.0 by [@github-actions](https://github.com/github-actions)[bot] in [#32](https://github.com/kylejcaron/coeftable/pull/32)
* feat: forest plot outlier handling. robust autoscale + margin-fade clipping by [@kylejcaron](https://github.com/kylejcaron) in [#33](https://github.com/kylejcaron/coeftable/pull/33)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.4.0...v0.5.0

[Changes][v0.5.0]


<a id="v0.4.0"></a>
# [v0.4.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.4.0) - 2026-08-14

<!-- Release notes generated using configuration in .github/release.yml at v0.4.0 -->

## What's Changed
### Maintenance
* build: align hatchling metadata floor by [@kylejcaron](https://github.com/kylejcaron) in [#30](https://github.com/kylejcaron/coeftable/pull/30)
* feature: support plot annotations by [@kylejcaron](https://github.com/kylejcaron) in [#31](https://github.com/kylejcaron/coeftable/pull/31)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.3.1...v0.4.0

[Changes][v0.4.0]


<a id="v0.3.1"></a>
# [v0.3.1](https://github.com/kylejcaron/coeftable/releases/tag/v0.3.1) - 2026-08-14

<!-- Release notes generated using configuration in .github/release.yml at v0.3.1 -->

## What's Changed
### Bug Fixes
* Fix row-group handling: labels spanning groups, row striping, and layout key collisions by [@kylejcaron](https://github.com/kylejcaron) in [#26](https://github.com/kylejcaron/coeftable/pull/26)
* Build core metadata 2.4 so releases pass validation by [@kylejcaron](https://github.com/kylejcaron) in [#27](https://github.com/kylejcaron/coeftable/pull/27)
### Maintenance
* Update changelog for v0.3.0 by [@github-actions](https://github.com/github-actions)[bot] in [#21](https://github.com/kylejcaron/coeftable/pull/21)
* Fix automated releases: PyPI Trusted Publishing rejects reusable workflows by [@kylejcaron](https://github.com/kylejcaron) in [#22](https://github.com/kylejcaron/coeftable/pull/22)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.3.0...v0.3.1

[Changes][v0.3.1]


<a id="v0.3.0"></a>
# [v0.3.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.3.0) - 2026-08-05

<!-- Release notes generated using configuration in .github/release.yml at v0.3.0 -->

## What's Changed
### Maintenance
* Update changelog for v0.2.1 by [@github-actions](https://github.com/github-actions)[bot] in [#13](https://github.com/kylejcaron/coeftable/pull/13)
* Document the PyPI trusted-publisher requirement for both entry points by [@kylejcaron](https://github.com/kylejcaron) in [#14](https://github.com/kylejcaron/coeftable/pull/14)
* Add collapsible group sections by [@kylejcaron](https://github.com/kylejcaron) in [#18](https://github.com/kylejcaron/coeftable/pull/18)
* Allow ref=None on Sparkline to drop the reference line and its domain constraint by [@kylejcaron](https://github.com/kylejcaron) in [#19](https://github.com/kylejcaron/coeftable/pull/19)
* Support multiple overlaid series in one sparkline cell by [@kylejcaron](https://github.com/kylejcaron) in [#20](https://github.com/kylejcaron/coeftable/pull/20)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.2.1...v0.3.0

[Changes][v0.3.0]


<a id="v0.2.1"></a>
# [v0.2.1](https://github.com/kylejcaron/coeftable/releases/tag/v0.2.1) - 2026-08-05

<!-- Release notes generated using configuration in .github/release.yml at v0.2.1 -->

## What's Changed
### Maintenance
* Update changelog for v0.2.0 by [@github-actions](https://github.com/github-actions)[bot] in [#11](https://github.com/kylejcaron/coeftable/pull/11)
* Publish releases to PyPI automatically by [@kylejcaron](https://github.com/kylejcaron) in [#12](https://github.com/kylejcaron/coeftable/pull/12)

## New Contributors
* [@github-actions](https://github.com/github-actions)[bot] made their first contribution in [#11](https://github.com/kylejcaron/coeftable/pull/11)

**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.2.0...v0.2.1

[Changes][v0.2.1]


<a id="v0.2.0"></a>
# [v0.2.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.2.0) - 2026-08-04

<!-- Release notes generated using configuration in .github/release.yml at v0.2.0 -->

## What's Changed
### Maintenance
* ci: add workflow_dispatch release workflow with semver bump by [@kylejcaron](https://github.com/kylejcaron) in [#7](https://github.com/kylejcaron/coeftable/pull/7)
* Sparkline column: inline line plots with uncertainty by [@kylejcaron](https://github.com/kylejcaron) in [#10](https://github.com/kylejcaron/coeftable/pull/10)


**Full Changelog**: https://github.com/kylejcaron/coeftable/compare/v0.1.0...v0.2.0

[Changes][v0.2.0]


<a id="v0.1.0"></a>
# [v0.1.0](https://github.com/kylejcaron/coeftable/releases/tag/v0.1.0) - 2026-07-28

<!-- Release notes generated using configuration in .github/release.yml at main -->

## What's Changed
### Maintenance
* chore: install pre-commit hooks during setup by [@kylejcaron](https://github.com/kylejcaron) in [#1](https://github.com/kylejcaron/coeftable/pull/1)
* ci: drop redundant lint and typecheck jobs by [@kylejcaron](https://github.com/kylejcaron) in [#2](https://github.com/kylejcaron/coeftable/pull/2)
* Theming by [@kylejcaron](https://github.com/kylejcaron) in [#3](https://github.com/kylejcaron/coeftable/pull/3)
* docs patch: restore Parameters section header on Forest docstring by [@kylejcaron](https://github.com/kylejcaron) in [#4](https://github.com/kylejcaron/coeftable/pull/4)
* chore: complete package metadata for PyPI publishing by [@kylejcaron](https://github.com/kylejcaron) in [#5](https://github.com/kylejcaron/coeftable/pull/5)
* docs: add hero image, fix stale theming section in README by [@kylejcaron](https://github.com/kylejcaron) in [#6](https://github.com/kylejcaron/coeftable/pull/6)

## New Contributors
* [@kylejcaron](https://github.com/kylejcaron) made their first contribution in [#1](https://github.com/kylejcaron/coeftable/pull/1)

**Full Changelog**: https://github.com/kylejcaron/coeftable/commits/v0.1.0

[Changes][v0.1.0]


[v0.16.0]: https://github.com/kylejcaron/coeftable/compare/v0.15.0...v0.16.0
[v0.15.0]: https://github.com/kylejcaron/coeftable/compare/v0.14.0...v0.15.0
[v0.14.0]: https://github.com/kylejcaron/coeftable/compare/v0.13.1...v0.14.0
[v0.13.1]: https://github.com/kylejcaron/coeftable/compare/v0.13.0...v0.13.1
[v0.13.0]: https://github.com/kylejcaron/coeftable/compare/v0.12.1...v0.13.0
[v0.12.1]: https://github.com/kylejcaron/coeftable/compare/v0.12.0...v0.12.1
[v0.12.0]: https://github.com/kylejcaron/coeftable/compare/v0.11.0...v0.12.0
[v0.11.0]: https://github.com/kylejcaron/coeftable/compare/v0.10.0...v0.11.0
[v0.10.0]: https://github.com/kylejcaron/coeftable/compare/v0.9.0...v0.10.0
[v0.9.0]: https://github.com/kylejcaron/coeftable/compare/v0.8.0...v0.9.0
[v0.8.0]: https://github.com/kylejcaron/coeftable/compare/v0.7.0...v0.8.0
[v0.7.0]: https://github.com/kylejcaron/coeftable/compare/v0.6.0...v0.7.0
[v0.6.0]: https://github.com/kylejcaron/coeftable/compare/v0.5.0...v0.6.0
[v0.5.0]: https://github.com/kylejcaron/coeftable/compare/v0.4.0...v0.5.0
[v0.4.0]: https://github.com/kylejcaron/coeftable/compare/v0.3.1...v0.4.0
[v0.3.1]: https://github.com/kylejcaron/coeftable/compare/v0.3.0...v0.3.1
[v0.3.0]: https://github.com/kylejcaron/coeftable/compare/v0.2.1...v0.3.0
[v0.2.1]: https://github.com/kylejcaron/coeftable/compare/v0.2.0...v0.2.1
[v0.2.0]: https://github.com/kylejcaron/coeftable/compare/v0.1.0...v0.2.0
[v0.1.0]: https://github.com/kylejcaron/coeftable/tree/v0.1.0

<!-- Generated by https://github.com/rhysd/changelog-from-release v3.9.1 -->
