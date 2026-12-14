"""Prominent projection information for flat OBN views."""


def add_projection_summary(html: str) -> str:
    """Keep the exact graph payload and add a projection badge beside its hint."""
    start = "<!-- OBN_PROJECTION_SUMMARY_START -->"
    end = "<!-- OBN_PROJECTION_SUMMARY_END -->"
    if start in html:
        index = html.index(start)
        html = html[:index] + html[html.index(end, index) + len(end):]
    if 'id="view-hint"' not in html or "</body>" not in html:
        raise ValueError("A flat OBN view and its interaction hint are required.")
    block = r'''<!-- OBN_PROJECTION_SUMMARY_START -->
<style>
.scene{display:grid;grid-template-rows:minmax(0,1fr) auto}.scene svg{min-height:0}.view-footer{display:flex;gap:10px 18px;align-items:center;justify-content:space-between;flex-wrap:wrap;padding:10px 18px;border-top:1px solid #d5dfeb;background:#f5f8fc}.view-footer .hint{position:static;margin:0;padding:0;background:none;font-size:12px}.view-footer #projection-summary{font:600 13px/1.4 system-ui;color:#153a66;background:#e8f2fc;border-color:#90b1d1;text-align:left;pointer-events:auto}#projection-details{width:min(700px,calc(100vw - 28px))}#projection-details h3{font-size:14px;margin:20px 0 7px}#projection-details p{line-height:1.6}#projection-details code{white-space:normal;overflow-wrap:anywhere}#projection-details [hidden]{display:none}
</style>
<dialog id="projection-details" aria-labelledby="projection-details-title"><div class="dialog-head"><h2 id="projection-details-title">Projection quality</h2><button type="button" id="close-projection-details">Close</button></div><p><strong id="projection-statistic"></strong></p><p id="projection-meaning"></p><section id="mds-projection-explanation"><h3>What the MDS percentage measures</h3><p>The displayed percentage is the sum of the two largest positive eigenvalues divided by the sum of all positive eigenvalues of the centred squared-distance matrix. It describes retained positive geometry, not the percentage of pairwise distances preserved. Negative eigenvalues are omitted from this percentage.</p><h3>Additional ways to measure distortion</h3><p><strong>Distance reconstruction error</strong> compares original distances d with plotted distances δ after fitting one common scale a: <code>E = sqrt(Σ(d − aδ)² / Σd²)</code>, summed over unordered pairs. Zero means exact reproduction up to scale; smaller is better.</p><p><strong>Neighbourhood preservation</strong> measures whether nearby representatives remain nearby in the plot. <strong>Negative eigenvalue fraction</strong> measures how far the input distances depart from Euclidean geometry. These additional diagnostics have not been computed for this view.</p></section><p class="note">Projection quality describes the displayed roundel representatives. Information lost when observations are merged into roundels is a separate issue. Distances, axes and graph memberships have not been changed by this display.</p></dialog>
<script>(()=>{
"use strict";
const hint=document.getElementById('view-hint'),dialog=document.getElementById('projection-details');
if(!hint||!dialog)return;
const footer=document.createElement('div'),button=document.createElement('button');footer.className='view-footer';button.type='button';button.id='projection-summary';button.setAttribute('aria-haspopup','dialog');button.setAttribute('aria-controls','projection-details');button.title='Projection quality and interpretation';
const value=Number(DATA.sidebar?.projection?.value),percentage=Number.isFinite(value)?`${(100*value).toFixed(1)}%`:'unavailable';let label,meaning;
if(DATA.layout_mode==='objective_space_2d'){
 label='Direct objective coordinates · no MDS';meaning='These panels plot the two objective centroids of each representative set directly. No MDS projection is applied. Showing a centroid does not preserve the shape or spread of the underlying population.';
 document.getElementById('mds-projection-explanation').hidden=true;
}else if(DATA.layout_mode==='decision_space_pca'){
 label=DATA.nodes.length<2?'PCA · one location':`PCA variance retained: ${percentage}`;meaning=DATA.nodes.length<2?'There is only one representative location, so a retained-variance percentage is not informative.':'This is the fraction of variance in the representative decision vectors retained by the two PCA axes. It is a PCA variance measure, rather than MDS distance accuracy.';
 document.getElementById('mds-projection-explanation').hidden=true;
}else{
 label=DATA.nodes.length<2?'MDS · one roundel':`MDS positive geometry retained: ${percentage}`;meaning=DATA.nodes.length<2?'There is only one representative roundel, so there are no pairwise distances with which to assess projection loss.':'Two-dimensional classical MDS approximates distances between the representative sets. The score below describes its eigenvalue decomposition; it does not directly measure distance reconstruction error.';
}
button.textContent=label+' · Details';document.getElementById('projection-statistic').textContent=label;document.getElementById('projection-meaning').textContent=meaning;
hint.before(footer);footer.append(hint,button);button.addEventListener('click',()=>dialog.showModal());document.getElementById('close-projection-details').addEventListener('click',()=>dialog.close());
})();</script>
<!-- OBN_PROJECTION_SUMMARY_END -->'''
    return html.replace("</body>", block + "\n</body>")
