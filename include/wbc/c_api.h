/* C interface of the whole-body controllers (libwbc_c_api.so).
 *
 * Joint vectors have 9 entries: base_x, base_y, base_yaw, arm_joint_1..6.
 * Poses, twists and accelerations are in the world frame, twists and
 * accelerations ordered [linear; angular]. Each obstacle is 7 doubles:
 * position xyz, velocity xyz, radius.
 *
 * A handle must not be used from two threads at the same time. No function
 * lets a C++ exception cross the interface. */
#ifndef WBC_C_API_H
#define WBC_C_API_H

#ifdef __cplusplus
extern "C" {
#endif

#define WBC_OK 0
#define WBC_ERROR_NULL (-1)       /* a required pointer is null */
#define WBC_ERROR_NOT_FINITE (-2) /* an input contains NaN or infinity */
#define WBC_ERROR_ARGUMENT (-3)   /* zero quaternion, negative count or radius */
#define WBC_ERROR_INTERNAL (-4)   /* C++ exception */

const char* wbc_version(void);

/* Create functions return NULL on failure. Destroy accepts NULL. */
void* wbc_qp_create(const char* urdf_path);
/* Same, with the period between compute calls used by the velocity bounds.
 * wbc_qp_create assumes 0.001 s. */
void* wbc_qp_create_with_period(const char* urdf_path, double control_period_s);
void wbc_qp_destroy(void* handle);
/* Forgets the solver warm start. */
void wbc_qp_reset(void* handle);

void* wbc_dls_create(const char* urdf_path);
void wbc_dls_destroy(void* handle);

/* Computes joint torques. target_twist, target_acc, obstacles (if
 * num_obstacles is 0) and every output except tau_out may be NULL.
 * Returns WBC_OK or an error code; on error tau_out and ddq_out are zero and
 * solved_out is 0. solved_out is also 0, with WBC_OK, when the solver failed
 * and tau_out holds the controller's fallback command.
 * min_clearance_out is +inf without obstacles. */
int wbc_qp_compute(void* handle, const double q[9], const double dq[9],
                   const double target_pos[3], const double target_quat_wxyz[4],
                   const double target_twist[6], const double target_acc[6],
                   const double* obstacles, int num_obstacles, double tau_out[9],
                   double ddq_out[9], double* solve_time_us_out, double* min_clearance_out,
                   int* solved_out);

int wbc_dls_compute(void* handle, const double q[9], const double dq[9],
                    const double target_pos[3], const double target_quat_wxyz[4],
                    const double target_twist[6], const double target_acc[6],
                    const double* obstacles, int num_obstacles, double tau_out[9],
                    double ddq_out[9], double* solve_time_us_out, double* min_clearance_out,
                    int* solved_out);

#ifdef __cplusplus
}
#endif

#endif /* WBC_C_API_H */
