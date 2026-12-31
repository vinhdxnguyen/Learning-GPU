// The heat kernel in nine languages, for the chapter "Nine ways to write one kernel". Complete programs: practice/13-routes.
export const ROUTES = [
['CUDA / HIP', `heat<<<grid, block>>>(v, u, nx, r);

__global__ void heat(double* v, const double* u, int nx, double r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i >= nx-1 || j >= nx-1) return;
    int c = j * nx + i;
    v[c] = (1-4*r)*u[c] + r*(u[c-1] + u[c+1] + u[c-nx] + u[c+nx]);
}`],
['C++17', `std::for_each(std::execution::par_unseq,
              cell.begin(), cell.end(), [=](int c) {
    v[c] = (1-4*r)*u[c] + r*(u[c-1] + u[c+1] + u[c-nx] + u[c+nx]);
});`],
['OpenMP', `#pragma omp target teams distribute parallel for collapse(2)
for (int j = 1; j < nx-1; ++j)
  for (int i = 1; i < nx-1; ++i) {
    int c = j * nx + i;
    v[c] = (1-4*r)*u[c] + r*(u[c-1] + u[c+1] + u[c-nx] + u[c+nx]);
  }`],
['OpenACC', `#pragma acc parallel loop collapse(2) present(u, v)
for (int j = 1; j < nx-1; ++j)
  for (int i = 1; i < nx-1; ++i) {
    int c = j * nx + i;
    v[c] = (1-4*r)*u[c] + r*(u[c-1] + u[c+1] + u[c-nx] + u[c+nx]);
  }`],
['Kokkos', `Kokkos::parallel_for(
  Kokkos::MDRangePolicy<Kokkos::Rank<2>>({1,1}, {nx-1,nx-1}),
  KOKKOS_LAMBDA(int j, int i) {
    v(j,i) = (1-4*r)*u(j,i)
           + r*(u(j,i-1) + u(j,i+1) + u(j-1,i) + u(j+1,i));
});`],
['SYCL', `q.parallel_for(sycl::range<2>(nx-2, nx-2), [=](sycl::id<2> id) {
    size_t c = (id[0]+1) * nx + id[1] + 1;
    v[c] = (1-4*r)*u[c] + r*(u[c-1] + u[c+1] + u[c-nx] + u[c+nx]);
});`],
['OpenCL', `kernel void heat(global double* v, global const double* u,
                 int nx, double r) {
    int c = (get_global_id(1)+1) * nx + get_global_id(0) + 1;
    v[c] = (1-4*r)*u[c] + r*(u[c-1] + u[c+1] + u[c-nx] + u[c+nx]);
}`],
['WebGPU', `@compute @workgroup_size(16, 16)
fn heat(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + 1;  let j = id.y + 1;
    if (i >= p.nx - 1 || j >= p.nx - 1) { return; }
    let c = j * p.nx + i;
    v[c] = (1 - 4*p.r) * u[c]
         + p.r * (u[c-1] + u[c+1] + u[c-p.nx] + u[c+p.nx]);
}`],
['Warp', `@wp.kernel
def heat(v: wp.array2d(dtype=float), u: wp.array2d(dtype=float), r: float):
    j, i = wp.tid()
    j, i = j + 1, i + 1
    v[j,i] = (1.0-4.0*r)*u[j,i] + r*(u[j,i-1] + u[j,i+1]
                                    + u[j-1,i] + u[j+1,i])`],
];
