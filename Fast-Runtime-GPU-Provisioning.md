# Introduction
Fast runtime GPU provisioning enables provisioning the GPU in seconds with no reboots using pre-built driver containers. This feature eliminates any dependency on machine configuration which triggers reboot and instead performs required operations at runtime. Reboot is a costly operation and added several minutes to the provisioning process. In many cases, especially in production, reboot is not even an option. Ultimately, the deployment process is simplified and accelerated.

# Details
In order to achieve this in the 1.2.1 release, 2 KMM features were leveraged. The first is setting the firmware search path on the fly which is required to load the out of tree firmware binaries on RHCOS. Second, we remove an in-tree intel_vsec driver on the fly which is required prior to loading the out-of-tree equivalent. Previously, both of these operations required a machine configuration which triggered unnecessary reboots. 

# Impact
This feature enables faster GPU provisioning without any reboots by performing configuration changes at runtime, a welcome change.

