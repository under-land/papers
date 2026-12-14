# Offline vector figure export

The flat OBN 2×2 viewer embeds these browser libraries directly into its HTML:

| Library | Version | Purpose | License |
| --- | --- | --- | --- |
| jsPDF | 4.2.1 | Create the downloadable PDF | MIT |
| svg2pdf.js | 2.9.0 | Convert the figure's SVG geometry to PDF vectors | MIT |
| opentype.js | 2.0.0 | Outline the bundled Computer Modern OTF glyphs for PDF | MIT |

The SVG and PNG renderers share the same drawing function. SVG retains text and
embeds regular/bold Computer Modern; PDF uses glyph outlines to preserve its
appearance without requiring installed fonts. PDF text is consequently not
searchable text. All formats retain the current figure settings and annotation
mode. No network requests, package installation or external CDN is needed at
viewing or export time.

The distributions are unmodified upstream browser bundles. `manifest.json`
records the public npm archive URLs and SHA-256 checksums of the selected bundle
and license files. Archive integrity was verified against npm package metadata
before extraction. Each library's redistribution notice is included alongside
its bundle and embedded in generated HTML. To update a library, verify upstream
compatibility and archive integrity, update the manifest, and validate both
figure modes and all three export formats visually in an offline browser.

Internal OBN focus views reuse all three libraries for graph-only PDF exports.
The libraries and licensed Computer Modern fonts are copied once per experiment
into `obn_export_assets/`. Fonts load when an internal view opens; PDF libraries
load on demand. Keep that folder with the exported HTML viewer tree. Internal
PNG, SVG and PDF downloads share the same graph, axes, colour scale and font
size setting (1–3em), using Computer Modern just like the 2×2 figures. SVG embeds
the fonts; PDF outlines their glyphs and retains vector geometry.
