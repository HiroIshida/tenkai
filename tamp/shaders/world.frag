#version 430
in vec3 p,n,col;
flat in int type;
layout(location=0) out vec4 coords;
layout(location=1) out vec4 normals;
layout(location=2) out vec4 colors;
void main(){
  coords=vec4(p,type);
  normals=vec4(normalize(n),1.);
  colors=vec4(col,1.);
}
