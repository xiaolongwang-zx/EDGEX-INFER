// Developer: xiaolong.wang
package dev.edgex.infer

import android.content.Context

/**
 * EdgeX-Infer framework entry point.
 * Handles native library loading and global initialization.
 */
object EdgeXInfer {
    private var initialized = false

    /**
     * Initialize the EdgeX-Infer framework.
     * Must be called before creating any task instances.
     */
    @JvmStatic
    fun init(context: Context) {
        if (initialized) return
        System.loadLibrary("edgex_jni")
        nativeInit(context.assets)
        initialized = true
    }

    /**
     * Get framework version string
     */
    @JvmStatic
    fun version(): String = "0.1.0"

    /**
     * Check if a specific backend is available on this device
     */
    @JvmStatic
    fun isBackendAvailable(backendId: Int): Boolean {
        ensureInitialized()
        return nativeIsBackendAvailable(backendId)
    }

    private fun ensureInitialized() {
        check(initialized) { "EdgeXInfer.init(context) must be called first" }
    }

    private external fun nativeInit(assetManager: Any)
    private external fun nativeIsBackendAvailable(backendId: Int): Boolean
}
