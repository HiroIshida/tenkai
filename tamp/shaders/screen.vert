#version 430
out vec2 st;
void main(){
  vec2 pts=vec2( (gl_VertexID<<1)&2,gl_VertexID&2);
  st=pts;
  gl_Position=vec4(pts*2-1,0.,1.);
}
