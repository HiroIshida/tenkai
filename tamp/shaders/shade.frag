#version 430
#define TILES SIDENUM
#define COUNT TILES*TILES
in vec2 st;
out vec4 color;
uniform sampler2DShadow shadow;
uniform sampler2D coords,normals,colors;
uniform mat4 light[COUNT];
uniform vec3 eye;
uniform vec2 placement;
uniform float target;
float saturate(float x) {return clamp(x,0.,1.);}
float lobe(vec3 a,vec3 b,float t) {return pow(saturate(dot(a,b)),t);}
void main() {
  vec4 position=texture(coords,st);
  vec3 p=position.xyz;
  int type=int(position.w+.1);
  vec3 v=normalize(eye-p);
  vec3 n=normalize(texture(normals,st).xyz);
  if (dot(n,v)<-.05) n*=-1.;
  vec3 r=reflect(-v,n);
  vec3 c=texture(colors,st).rgb;
  float spec=1.;
  bool floor0=type==TABLE_IDX && p.z<.001;
  bool table=type==TABLE_IDX && p.z>.19994;
  bool obj=type>=11 && type<TABLE_IDX-1;
  if (table){
    vec2 a=abs(fract((p.xy-vec2(.54,0))*10.+.5)-.5);
    float line=1.-smoothstep(.001,.008,min(a.x,a.y));
    c+=vec3(.033,.04,.052)*line;
    vec2 delta=(p.xy-placement);
    float circle=length(delta);
    float around=atan(delta.y,delta.x);
    float ring=1.-smoothstep(.00055,.00124,abs(circle-.037));
    float dash=smoothstep(-.53,-.1,cos(around*16.));
    float spot=1.-smoothstep(.036,.037,circle);
    c=mix(c,vec3(1.,.67,.33),target*(dash*ring*.91+.125*spot));
  }
  vec2 sum=vec2(0);
  vec2 avail=vec2(0);
  for (int i=0;i<COUNT;i++){
    vec3 d=-1.8*vec3(light[i][0].z,light[i][1].z,light[i][2].z);
    float dp=dot(n,d);
    if (dp<=0.) continue;
    vec3 q=(light[i]*vec4(p+n*.00145+d*.00024,1.)).xyz*.5+.5;
    float s=1.;
    if (min(q.x,q.y)>.001 && max(q.x,q.y)<.999){
      vec2 uv=(q.xy+vec2(i%TILES,i/TILES))/float(TILES);
      s=texture(shadow,vec3(uv,q.z));
    }
    int l=int(i>=COUNT/2);
    sum[l]+=dp*s;
    avail[l]+=dp;
  }
  vec2 frac=(sum+.002)/(avail+.002);
  float key=sum.x/float(COUNT/2);
  float ambient=(.315+.27*n.z)*(.19+.81*frac.y);
  if(type==TABLE_IDX && !table)spec=.46;
  if(table)spec=.22;
  if(obj)spec=.8;
  vec3 irradiance=vec3(1.035,.995,.966)*key*.64+ambient*vec3(.828,.93,1.04);
  irradiance+=vec3(.090,.094,.107)*(.37+.63*frac.y);
  float rim=lobe(n,normalize(vec3(.37,.92,.62)),3.);
  irradiance+=rim*.36*vec3(.84,.94,1.08)*frac.y;
  float f=pow(1.-saturate(dot(v,n)),4.);
  float gloss=.19*lobe(r,normalize(vec3(-.33,-.6,1.)),36.)*frac.x+.235*lobe(r,normalize(vec3(.35,.7,.68)),27.)*frac.y+.035*lobe(r,normalize(vec3(.3,-1.,.15)),16.);
  gloss+=.046*lobe(r,normalize(vec3(1.,.0,.35)),8.)+.035*lobe(r,normalize(vec3(-1.,.0,.35)),8.);
  float fresnel=f*(.06+.12*max(r.z,0.));
  vec3 pixel=pow(c,vec3(2.2))*irradiance+spec*(gloss+fresnel)*mix(vec3(.80,.88,1.),vec3(1.),frac.y);
  if(floor0){
      float far=smoothstep(.6,2.2,length(p.xy-vec2(.28,0)));
      pixel=mix(pixel,vec3(.68,.735,.79),far);
  }
  if (position.w<.5 && length(p)<.000001)pixel=vec3(.68,.735,.79);
  vec3 srgb=pow(max(vec3(0),pixel),vec3(1./2.2));
  srgb=mix(srgb,vec3(.86)+.14*(1.-exp(-max(srgb-.86,0.)/.17)),step(.86,srgb));
  srgb=srgb*(1.0-.093*dot(st-.5,st-.5));
  color=vec4(srgb,1.);
}
