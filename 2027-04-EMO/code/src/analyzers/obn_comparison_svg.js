// Vector counterpart of the canvas operations used by the publication figure.
// Both formats call drawPlate: geometry and display settings have one source.
class OBNVectorContext {
  constructor(width,height,fontCss){
    this.ns='http://www.w3.org/2000/svg';this.root=document.createElementNS(this.ns,'svg');
    for(const [key,value] of Object.entries({xmlns:this.ns,width,height,viewBox:`0 0 ${width} ${height}`}))this.root.setAttribute(key,value);
    this.defs=this.element('defs',{},false);const style=document.createElementNS(this.ns,'style');style.textContent=fontCss;this.defs.append(style);
    this.state={fillStyle:'#000',strokeStyle:'#000',globalAlpha:1,lineWidth:1,lineCap:'butt',lineJoin:'miter',miterLimit:10,font:'10px sans-serif',textAlign:'start',textBaseline:'alphabetic',matrix:[1,0,0,1,0,0]};this.stack=[];this.path=[];this.gradientIndex=0;this.measure=document.createElement('canvas').getContext('2d');
  }
  element(name,attributes={},styled=true){const item=document.createElementNS(this.ns,name);for(const [key,value] of Object.entries(attributes))item.setAttribute(key,String(value));if(styled){const m=this.state.matrix;if(m.some((v,i)=>v!==[1,0,0,1,0,0][i]))item.setAttribute('transform',`matrix(${m.join(' ')})`);if(this.globalAlpha!==1)item.setAttribute('opacity',this.globalAlpha)}this.root.append(item);return item}
  save(){this.stack.push({...this.state,matrix:[...this.state.matrix]})}
  restore(){if(this.stack.length)this.state=this.stack.pop()}
  translate(x,y){const m=this.state.matrix;m[4]+=m[0]*x+m[2]*y;m[5]+=m[1]*x+m[3]*y}
  rotate(angle){const [a,b,c,d,e,f]=this.state.matrix,co=Math.cos(angle),si=Math.sin(angle);this.state.matrix=[a*co+c*si,b*co+d*si,c*co-a*si,d*co-b*si,e,f]}
  beginPath(){this.path=[]}
  moveTo(x,y){this.path.push(`M ${x} ${y}`)}
  lineTo(x,y){this.path.push(`L ${x} ${y}`)}
  bezierCurveTo(a,b,c,d,e,f){this.path.push(`C ${a} ${b} ${c} ${d} ${e} ${f}`)}
  quadraticCurveTo(a,b,c,d){this.path.push(`Q ${a} ${b} ${c} ${d}`)}
  closePath(){this.path.push('Z')}
  arc(x,y,r,start,end,counterclockwise=false){
    const sx=x+r*Math.cos(start),sy=y+r*Math.sin(start),sweep=counterclockwise?0:1;
    this.path.push(`${this.path.length?'L':'M'} ${sx} ${sy}`);
    if(Math.abs(end-start)>=2*Math.PI-1e-10){const mx=x+r*Math.cos(start+Math.PI),my=y+r*Math.sin(start+Math.PI);this.path.push(`A ${r} ${r} 0 1 ${sweep} ${mx} ${my}`,`A ${r} ${r} 0 1 ${sweep} ${sx} ${sy}`)}
    else{let span=counterclockwise?start-end:end-start;span=(span%(2*Math.PI)+2*Math.PI)%(2*Math.PI);this.path.push(`A ${r} ${r} 0 ${span>Math.PI?1:0} ${sweep} ${x+r*Math.cos(end)} ${y+r*Math.sin(end)}`)}
  }
  paint(value){return value&&typeof value==='object'&&value.svgId?`url(#${value.svgId})`:value}
  strokeAttrs(){return {fill:'none',stroke:this.paint(this.strokeStyle),'stroke-width':this.lineWidth,'stroke-linecap':this.lineCap,'stroke-linejoin':this.lineJoin,'stroke-miterlimit':this.miterLimit}}
  fill(){this.element('path',{d:this.path.join(' '),fill:this.paint(this.fillStyle),stroke:'none'})}
  stroke(){this.element('path',{d:this.path.join(' '),...this.strokeAttrs()})}
  fillRect(x,y,width,height){this.element('rect',{x,y,width,height,fill:this.paint(this.fillStyle),stroke:'none'})}
  strokeRect(x,y,width,height){this.element('rect',{x,y,width,height,...this.strokeAttrs()})}
  createLinearGradient(x1,y1,x2,y2){const id=`figure-gradient-${++this.gradientIndex}`,gradient=document.createElementNS(this.ns,'linearGradient');for(const [key,value] of Object.entries({id,x1,y1,x2,y2,gradientUnits:'userSpaceOnUse'}))gradient.setAttribute(key,value);this.defs.append(gradient);return {svgId:id,addColorStop:(offset,color)=>{const stop=document.createElementNS(this.ns,'stop');stop.setAttribute('offset',offset);stop.setAttribute('stop-color',color);gradient.append(stop)}}}
  fillText(value,x,y){const match=this.font.match(/^(?:(\d+)\s+)?(\d+(?:\.\d+)?)px/);if(!match)throw Error('Unsupported figure font');const weight=match[1]||'400',size=Number(match[2]);this.measure.font=this.font;const item=this.element('text',{x,y,fill:this.paint(this.fillStyle),'font-family':'Computer Modern','font-size':size,'font-weight':weight,'text-anchor':({center:'middle',right:'end',end:'end'})[this.textAlign]||'start','data-text-width':this.measure.measureText(String(value)).width});item.textContent=String(value)}
  svg(){return this.root}
}
for(const property of ['fillStyle','strokeStyle','globalAlpha','lineWidth','lineCap','lineJoin','miterLimit','font','textAlign','textBaseline'])Object.defineProperty(OBNVectorContext.prototype,property,{get(){return this.state[property]},set(value){this.state[property]=value}});

let parsedComputerModern=null;
function fontPathData(path){
  // Serialize explicit coordinates: the font parser's path optimiser can emit
  // invalid coordinates for some CFF glyph sequences.
  const fields={M:['x','y'],L:['x','y'],C:['x1','y1','x2','y2','x','y'],Q:['x1','y1','x','y'],Z:[]};
  return path.commands.map(command=>{const keys=fields[command.type];if(!keys)throw Error('Unsupported glyph path command');return command.type+' '+keys.map(key=>{const value=command[key];if(!Number.isFinite(value))throw Error('Invalid glyph coordinate');return Number(value.toFixed(5))}).join(' ')}).join(' ');
}
function computerModernFonts(){
  if(parsedComputerModern)return parsedComputerModern;
  const fonts=new Map(),css=document.getElementById('comparison-fonts').textContent;
  for(const match of css.matchAll(/font-weight:(400|700);[\s\S]*?base64,([^"\s]+)/g)){
    const bytes=Uint8Array.from(atob(match[2]),character=>character.charCodeAt(0));fonts.set(Number(match[1]),opentype.parse(bytes.buffer));
  }
  if(fonts.size!==2)throw Error('The embedded Computer Modern fonts are unavailable');
  parsedComputerModern=fonts;return fonts;
}
function outlineFigureText(svg){
  const copy=svg.cloneNode(true),fonts=computerModernFonts();
  for(const text of copy.querySelectorAll('text')){
    const size=Number(text.getAttribute('font-size')),font=fonts.get(Number(text.getAttribute('font-weight'))>=600?700:400),value=text.textContent;
    const width=font.getAdvanceWidth(value,size,{kerning:true}),measured=Number(text.getAttribute('data-text-width')),factor=width>0?measured/width:1;
    const anchor=text.getAttribute('text-anchor'),x=Number(text.getAttribute('x'))-(anchor==='middle'?measured/2:anchor==='end'?measured:0),y=Number(text.getAttribute('y'));
    const glyphs=font.getPath(value,0,0,size,{kerning:true}),path=document.createElementNS('http://www.w3.org/2000/svg','path');
    path.setAttribute('d',fontPathData(glyphs));path.setAttribute('fill',text.getAttribute('fill'));path.setAttribute('transform',`${text.getAttribute('transform')||''} translate(${x} ${y}) scale(${factor} 1)`);
    if(text.hasAttribute('opacity'))path.setAttribute('opacity',text.getAttribute('opacity'));text.replaceWith(path);
  }
  // Font outlines make the PDF independent of the recipient's installed fonts.
  for(const style of copy.querySelectorAll('style'))style.remove();
  return copy;
}
async function svgFigurePdf(svg){
  const width=Number(svg.getAttribute('width'))*.75,height=Number(svg.getAttribute('height'))*.75;
  const pdf=new jspdf.jsPDF({orientation:width>=height?'landscape':'portrait',unit:'pt',format:[width,height],compress:true,precision:8});
  const vector=outlineFigureText(svg);vector.style.position='absolute';vector.style.left='-100000px';document.body.append(vector);
  try{await pdf.svg(vector,{x:0,y:0,width,height})}finally{vector.remove()}
  return pdf.output('blob');
}
