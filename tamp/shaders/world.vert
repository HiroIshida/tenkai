#version 430
in vec3 xyz;
in vec3 normal;
in vec3 albedo;
in float index_m;
uniform mat4 vp,world[TRANSFORMS];
out vec3 p,n,col;
flat out int type;
void main() {
  type=int(index_m);
  mat4 mx=world[type];
  p=(mx*vec4(xyz,1)).xyz;
  n=mat3(mx)*normal;
  col=albedo;
  gl_Position=vp*vec4(p,1);
}
