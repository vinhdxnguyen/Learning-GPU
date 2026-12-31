// Route: OpenCL. The kernel is text that the driver compiles while the program runs.
// Build:  g++ -O3 opencl.cpp -lOpenCL        Runs on whatever OpenCL driver is installed, CPU or GPU.
#define CL_TARGET_OPENCL_VERSION 120
#include "check.h"
#include <CL/cl.h>
const char* source = R"(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
kernel void heat(global double* out, global const double* in, int nx, double r) {
  const int c = (get_global_id(1) + 1) * nx + get_global_id(0) + 1;
  out[c] = (1 - 4 * r) * in[c] + r * (in[c - 1] + in[c + 1] + in[c - nx] + in[c + nx]);
})";
#define OK(x) do { cl_int e_ = (x); if (e_) { std::printf("OpenCL error %d in line %d\n", e_, __LINE__); std::exit(1); } } while (0)
int main(int argc, char** argv) {
  Heat H(argc, argv); const cl_int nx = H.nx; const size_t bytes = H.start.size() * 8, range[2] = {(size_t)nx - 2, (size_t)nx - 2}; cl_int e;
  cl_platform_id platform; cl_device_id device; OK(clGetPlatformIDs(1, &platform, nullptr)); OK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, nullptr));
  cl_context ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &e); OK(e);
  cl_command_queue q = clCreateCommandQueue(ctx, device, 0, &e); OK(e);
  cl_program p = clCreateProgramWithSource(ctx, 1, &source, nullptr, &e); OK(e); OK(clBuildProgram(p, 1, &device, "", nullptr, nullptr));
  cl_kernel k = clCreateKernel(p, "heat", &e); OK(e);
  cl_mem u = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes, H.start.data(), &e), v = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes, H.start.data(), &e); OK(e);
  OK(clSetKernelArg(k, 2, 4, &nx)); OK(clSetKernelArg(k, 3, 8, &H.r)); const double t0 = now();
  for (int s = 0; s < H.steps; ++s) { OK(clSetKernelArg(k, 0, sizeof v, &v)); OK(clSetKernelArg(k, 1, sizeof u, &u)); OK(clEnqueueNDRangeKernel(q, k, 2, nullptr, range, nullptr, 0, nullptr, nullptr)); std::swap(u, v); }
  OK(clFinish(q)); const double t = now() - t0; std::vector<double> out(H.start.size()); OK(clEnqueueReadBuffer(q, u, CL_TRUE, 0, bytes, out.data(), 0, nullptr, nullptr));
  char name[128], line[160]; OK(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof name, name, nullptr)); std::snprintf(line, sizeof line, "OpenCL, %.24s", name); return H.report(line, out.data(), t);
}
