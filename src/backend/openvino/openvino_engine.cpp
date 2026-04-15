// Developer: xiaolong.wang
#include "backend/openvino/openvino_engine.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef BOOLEAN WIN_BOOLEAN;
#else
#include <dlfcn.h>
#endif

#include <openvino/c/openvino.h>

namespace edgex {

namespace {

namespace fs = std::filesystem;

#if defined(_WIN32)
constexpr char kOpenVinoLibraryName[] = "openvino_c.dll";
constexpr char kEnvPathSeparator = ';';
#else
constexpr char kOpenVinoLibraryName[] = "libopenvino_c.so";
constexpr char kEnvPathSeparator = ':';
#endif

std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

std::string ToUpper(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return value;
}

std::vector<std::string> SplitPaths(const std::string& value, char delimiter) {
    std::vector<std::string> parts;
    std::stringstream stream(value);
    std::string item;
    while (std::getline(stream, item, delimiter)) {
        if (!item.empty()) parts.push_back(item);
    }
    return parts;
}

bool DataTypeToOpenVino(DataType dtype, ov_element_type_e& element_type) {
    switch (dtype) {
    case DataType::kFloat32:
        element_type = F32;
        return true;
    case DataType::kFloat16:
        element_type = F16;
        return true;
    case DataType::kInt8:
        element_type = I8;
        return true;
    case DataType::kUint8:
        element_type = U8;
        return true;
    case DataType::kInt32:
        element_type = I32;
        return true;
    }
    return false;
}

bool OpenVinoToDataType(ov_element_type_e element_type, DataType& dtype) {
    switch (element_type) {
    case F32:
        dtype = DataType::kFloat32;
        return true;
    case F16:
        dtype = DataType::kFloat16;
        return true;
    case I8:
        dtype = DataType::kInt8;
        return true;
    case U8:
        dtype = DataType::kUint8;
        return true;
    case I32:
        dtype = DataType::kInt32;
        return true;
    default:
        return false;
    }
}

std::vector<int64_t> ToOpenVinoShape(const std::vector<int>& shape) {
    std::vector<int64_t> dims;
    dims.reserve(shape.size());
    for (int dim : shape) {
        dims.push_back(static_cast<int64_t>(dim));
    }
    return dims;
}

std::vector<int> ToTensorShape(const ov_shape_t& shape) {
    std::vector<int> dims;
    dims.reserve(static_cast<size_t>(std::max<int64_t>(shape.rank, 0)));
    for (int64_t i = 0; i < shape.rank; ++i) {
        dims.push_back(static_cast<int>(shape.dims[i]));
    }
    return dims;
}

#if defined(_WIN32)
void* LoadDynamicLibrary(const std::string& path) {
    HMODULE handle = LoadLibraryA(path.c_str());
    return reinterpret_cast<void*>(handle);
}

void UnloadDynamicLibrary(void* handle) {
    if (handle) {
        FreeLibrary(reinterpret_cast<HMODULE>(handle));
    }
}

void* ResolveSymbol(void* handle, const char* name) {
    if (!handle) return nullptr;
    return reinterpret_cast<void*>(
        GetProcAddress(reinterpret_cast<HMODULE>(handle), name));
}
#else
void* LoadDynamicLibrary(const std::string& path) {
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
}

void UnloadDynamicLibrary(void* handle) {
    if (handle) {
        dlclose(handle);
    }
}

void* ResolveSymbol(void* handle, const char* name) {
    if (!handle) return nullptr;
    return dlsym(handle, name);
}
#endif

}  // namespace

struct OpenVinoEngine::OpenVinoApi {
    using GetErrorInfoFn = const char*(OPENVINO_C_API_CALLBACK*)(ov_status_e);
    using GetLastErrMsgFn = const char*(OPENVINO_C_API_CALLBACK*)();
    using FreeMemoryFn = void(OPENVINO_C_API_CALLBACK*)(const char*);
    using CoreCreateFn = ov_status_e(OPENVINO_C_API_CALLBACK*)(ov_core_t**);
    using CoreFreeFn = void(OPENVINO_C_API_CALLBACK*)(ov_core_t*);
    using CoreReadModelFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_core_t*, const char*, const char*, ov_model_t**);
    using CoreCompileModelFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_core_t*,
                                              const ov_model_t*,
                                              const char*,
                                              const size_t,
                                              ov_compiled_model_t**,
                                              ...);
    using CoreGetAvailableDevicesFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_core_t*, ov_available_devices_t*);
    using AvailableDevicesFreeFn = void(OPENVINO_C_API_CALLBACK*)(ov_available_devices_t*);
    using ModelFreeFn = void(OPENVINO_C_API_CALLBACK*)(ov_model_t*);
    using CompiledModelInputsSizeFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_compiled_model_t*, size_t*);
    using CompiledModelInputByIndexFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_compiled_model_t*, const size_t, ov_output_const_port_t**);
    using CompiledModelOutputsSizeFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_compiled_model_t*, size_t*);
    using CompiledModelOutputByIndexFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_compiled_model_t*, const size_t, ov_output_const_port_t**);
    using CompiledModelCreateInferRequestFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_compiled_model_t*, ov_infer_request_t**);
    using CompiledModelFreeFn = void(OPENVINO_C_API_CALLBACK*)(ov_compiled_model_t*);
    using ConstPortGetShapeFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_output_const_port_t*, ov_shape_t*);
    using PortGetAnyNameFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_output_const_port_t*, char**);
    using PortGetElementTypeFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_output_const_port_t*, ov_element_type_e*);
    using OutputConstPortFreeFn = void(OPENVINO_C_API_CALLBACK*)(ov_output_const_port_t*);
    using InferRequestSetInputTensorByIndexFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(ov_infer_request_t*, const size_t, const ov_tensor_t*);
    using InferRequestGetOutputTensorByIndexFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_infer_request_t*, const size_t, ov_tensor_t**);
    using InferRequestInferFn = ov_status_e(OPENVINO_C_API_CALLBACK*)(ov_infer_request_t*);
    using InferRequestFreeFn = void(OPENVINO_C_API_CALLBACK*)(ov_infer_request_t*);
    using TensorCreateFromHostPtrFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_element_type_e, const ov_shape_t, void*, ov_tensor_t**);
    using TensorGetShapeFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_tensor_t*, ov_shape_t*);
    using TensorGetElementTypeFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_tensor_t*, ov_element_type_e*);
    using TensorGetByteSizeFn =
        ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_tensor_t*, size_t*);
    using TensorDataFn = ov_status_e(OPENVINO_C_API_CALLBACK*)(const ov_tensor_t*, void**);
    using TensorFreeFn = void(OPENVINO_C_API_CALLBACK*)(ov_tensor_t*);
    using ShapeFreeFn = ov_status_e(OPENVINO_C_API_CALLBACK*)(ov_shape_t*);
    using ShutdownFn = void(OPENVINO_C_API_CALLBACK*)();

    GetErrorInfoFn get_error_info = nullptr;
    GetLastErrMsgFn get_last_err_msg = nullptr;
    FreeMemoryFn free_memory = nullptr;
    CoreCreateFn core_create = nullptr;
    CoreFreeFn core_free = nullptr;
    CoreReadModelFn core_read_model = nullptr;
    CoreCompileModelFn core_compile_model = nullptr;
    CoreGetAvailableDevicesFn core_get_available_devices = nullptr;
    AvailableDevicesFreeFn available_devices_free = nullptr;
    ModelFreeFn model_free = nullptr;
    CompiledModelInputsSizeFn compiled_model_inputs_size = nullptr;
    CompiledModelInputByIndexFn compiled_model_input_by_index = nullptr;
    CompiledModelOutputsSizeFn compiled_model_outputs_size = nullptr;
    CompiledModelOutputByIndexFn compiled_model_output_by_index = nullptr;
    CompiledModelCreateInferRequestFn compiled_model_create_infer_request = nullptr;
    CompiledModelFreeFn compiled_model_free = nullptr;
    ConstPortGetShapeFn const_port_get_shape = nullptr;
    PortGetAnyNameFn port_get_any_name = nullptr;
    PortGetElementTypeFn port_get_element_type = nullptr;
    OutputConstPortFreeFn output_const_port_free = nullptr;
    InferRequestSetInputTensorByIndexFn infer_request_set_input_tensor_by_index = nullptr;
    InferRequestGetOutputTensorByIndexFn infer_request_get_output_tensor_by_index = nullptr;
    InferRequestInferFn infer_request_infer = nullptr;
    InferRequestFreeFn infer_request_free = nullptr;
    TensorCreateFromHostPtrFn tensor_create_from_host_ptr = nullptr;
    TensorGetShapeFn tensor_get_shape = nullptr;
    TensorGetElementTypeFn tensor_get_element_type = nullptr;
    TensorGetByteSizeFn tensor_get_byte_size = nullptr;
    TensorDataFn tensor_data = nullptr;
    TensorFreeFn tensor_free = nullptr;
    ShapeFreeFn shape_free = nullptr;
    ShutdownFn shutdown = nullptr;

    bool Load(void* handle) {
#define LOAD_SYMBOL(field, symbol_name)                                                     \
        field = reinterpret_cast<decltype(field)>(ResolveSymbol(handle, symbol_name));      \
        if (!(field)) return false

        LOAD_SYMBOL(get_error_info, "ov_get_error_info");
        LOAD_SYMBOL(get_last_err_msg, "ov_get_last_err_msg");
        LOAD_SYMBOL(free_memory, "ov_free");
        LOAD_SYMBOL(core_create, "ov_core_create");
        LOAD_SYMBOL(core_free, "ov_core_free");
        LOAD_SYMBOL(core_read_model, "ov_core_read_model");
        LOAD_SYMBOL(core_compile_model, "ov_core_compile_model");
        LOAD_SYMBOL(core_get_available_devices, "ov_core_get_available_devices");
        LOAD_SYMBOL(available_devices_free, "ov_available_devices_free");
        LOAD_SYMBOL(model_free, "ov_model_free");
        LOAD_SYMBOL(compiled_model_inputs_size, "ov_compiled_model_inputs_size");
        LOAD_SYMBOL(compiled_model_input_by_index, "ov_compiled_model_input_by_index");
        LOAD_SYMBOL(compiled_model_outputs_size, "ov_compiled_model_outputs_size");
        LOAD_SYMBOL(compiled_model_output_by_index, "ov_compiled_model_output_by_index");
        LOAD_SYMBOL(compiled_model_create_infer_request, "ov_compiled_model_create_infer_request");
        LOAD_SYMBOL(compiled_model_free, "ov_compiled_model_free");
        LOAD_SYMBOL(const_port_get_shape, "ov_const_port_get_shape");
        LOAD_SYMBOL(port_get_any_name, "ov_port_get_any_name");
        LOAD_SYMBOL(port_get_element_type, "ov_port_get_element_type");
        LOAD_SYMBOL(output_const_port_free, "ov_output_const_port_free");
        LOAD_SYMBOL(infer_request_set_input_tensor_by_index, "ov_infer_request_set_input_tensor_by_index");
        LOAD_SYMBOL(infer_request_get_output_tensor_by_index, "ov_infer_request_get_output_tensor_by_index");
        LOAD_SYMBOL(infer_request_infer, "ov_infer_request_infer");
        LOAD_SYMBOL(infer_request_free, "ov_infer_request_free");
        LOAD_SYMBOL(tensor_create_from_host_ptr, "ov_tensor_create_from_host_ptr");
        LOAD_SYMBOL(tensor_get_shape, "ov_tensor_get_shape");
        LOAD_SYMBOL(tensor_get_element_type, "ov_tensor_get_element_type");
        LOAD_SYMBOL(tensor_get_byte_size, "ov_tensor_get_byte_size");
        LOAD_SYMBOL(tensor_data, "ov_tensor_data");
        LOAD_SYMBOL(tensor_free, "ov_tensor_free");
        LOAD_SYMBOL(shape_free, "ov_shape_free");
        LOAD_SYMBOL(shutdown, "ov_shutdown");

#undef LOAD_SYMBOL
        return true;
    }
};

OpenVinoEngine::OpenVinoEngine() = default;

OpenVinoEngine::~OpenVinoEngine() {
    ResetRuntime();
}

bool OpenVinoEngine::Init(const EngineConfig& config) {
    ResetRuntime();

    config_ = config;
    allow_fallback_ = GetBoolOption("allow_fallback", true);
    requested_device_ = NormalizeDeviceName(
        GetStringOption("device", GetStringOption("target", "cpu")));

    if (!ConfigureRuntime()) {
        ResetRuntime();
        return false;
    }

    initialized_ = true;
    using_openvino_ = true;
    return true;
}

bool OpenVinoEngine::SetInput(int index, const TensorBuffer& tensor) {
    if (index != 0 || tensor.Empty() || tensor.shape.empty()) return false;

    const size_t expected_bytes = NumElements(tensor.shape) * DataTypeSize(tensor.dtype);
    if (expected_bytes != tensor.ByteSize()) return false;

    input_tensor_ = tensor;
    return true;
}

bool OpenVinoEngine::Run() {
    if (!initialized_ || !infer_request_ || input_tensor_.Empty()) return false;

    ov_element_type_e element_type = DYNAMIC;
    if (!DataTypeToOpenVino(input_tensor_.dtype, element_type)) return false;

    std::vector<int64_t> dims = ToOpenVinoShape(input_tensor_.shape);
    ov_shape_t shape{static_cast<int64_t>(dims.size()), dims.data()};
    ov_tensor_t* input_tensor = nullptr;

    ov_status_e status = api_->tensor_create_from_host_ptr(
        element_type, shape, input_tensor_.bytes.data(), &input_tensor);
    if (status != OK || !input_tensor) {
        std::cerr << FormatStatusMessage("ov_tensor_create_from_host_ptr", status)
                  << std::endl;
        return false;
    }

    status = api_->infer_request_set_input_tensor_by_index(infer_request_, 0, input_tensor);
    api_->tensor_free(input_tensor);
    if (status != OK) {
        std::cerr << FormatStatusMessage("ov_infer_request_set_input_tensor_by_index", status)
                  << std::endl;
        return false;
    }

    status = api_->infer_request_infer(infer_request_);
    if (status != OK) {
        std::cerr << FormatStatusMessage("ov_infer_request_infer", status) << std::endl;
        return false;
    }

    return LoadOutputTensors();
}

bool OpenVinoEngine::GetOutput(int index, TensorBuffer& tensor) {
    if (index < 0 || index >= static_cast<int>(output_tensors_.size())) return false;
    tensor = output_tensors_[index];
    return true;
}

std::vector<TensorInfo> OpenVinoEngine::GetInputInfo() const {
    return input_infos_;
}

std::vector<TensorInfo> OpenVinoEngine::GetOutputInfo() const {
    return output_infos_;
}

bool OpenVinoEngine::ConfigureRuntime() {
    if (!LoadRuntimeLibrary()) return false;
    if (!CreateCore()) return false;
    if (!ReadModel()) return false;

    if (CompileModelForDevice(requested_device_)) return true;
    if (!allow_fallback_ || requested_device_ == "CPU") return false;

    std::cerr << "[OpenVINO] requested device '" << requested_device_
              << "' failed, retrying with CPU" << std::endl;
    return CompileModelForDevice("CPU");
}

bool OpenVinoEngine::LoadRuntimeLibrary() {
    if (runtime_library_ && api_) return true;

    const std::vector<std::string> search_directories = GetRuntimeSearchDirectories();

    for (const auto& directory : search_directories) {
        AppendDirectoryToSearchPath(directory);
    }

    for (const auto& directory : search_directories) {
        fs::path dll_path = fs::path(directory) / kOpenVinoLibraryName;
        if (!fs::exists(dll_path)) continue;

        runtime_library_ = LoadDynamicLibrary(dll_path.string());
        if (!runtime_library_) continue;

        api_ = std::make_unique<OpenVinoApi>();
        if (api_->Load(runtime_library_)) {
            return true;
        }

        api_.reset();
        UnloadDynamicLibrary(runtime_library_);
        runtime_library_ = nullptr;
    }

    runtime_library_ = LoadDynamicLibrary(kOpenVinoLibraryName);
    if (!runtime_library_) return false;

    api_ = std::make_unique<OpenVinoApi>();
    if (api_->Load(runtime_library_)) {
        return true;
    }

    api_.reset();
    UnloadDynamicLibrary(runtime_library_);
    runtime_library_ = nullptr;
    return false;
}

bool OpenVinoEngine::CreateCore() {
    ov_status_e status = api_->core_create(&core_);
    if (status != OK || !core_) {
        std::cerr << FormatStatusMessage("ov_core_create", status) << std::endl;
        return false;
    }

    ov_available_devices_t devices{};
    status = api_->core_get_available_devices(core_, &devices);
    if (status == OK) {
        std::ostringstream oss;
        oss << "[OpenVINO] available devices:";
        for (size_t i = 0; i < devices.size; ++i) {
            oss << ' ' << devices.devices[i];
        }
        std::cout << oss.str() << std::endl;
        api_->available_devices_free(&devices);
    }
    return true;
}

bool OpenVinoEngine::ReadModel() {
    ov_status_e status =
        api_->core_read_model(core_, config_.model_path.c_str(), nullptr, &model_);
    if (status != OK || !model_) {
        std::cerr << FormatStatusMessage("ov_core_read_model", status) << std::endl;
        return false;
    }
    return true;
}

bool OpenVinoEngine::CompileModelForDevice(const std::string& device_name) {
    ResetCompiledState();

    ov_status_e status = api_->core_compile_model(
        core_, model_, device_name.c_str(), 0, &compiled_model_);
    if (status != OK || !compiled_model_) {
        std::cerr << FormatStatusMessage("ov_core_compile_model", status)
                  << " device=" << device_name << std::endl;
        return false;
    }

    status = api_->compiled_model_create_infer_request(compiled_model_, &infer_request_);
    if (status != OK || !infer_request_) {
        std::cerr << FormatStatusMessage("ov_compiled_model_create_infer_request", status)
                  << std::endl;
        return false;
    }

    if (!QueryModelPorts()) return false;

    active_device_ = device_name;
    return true;
}

bool OpenVinoEngine::QueryModelPorts() {
    input_infos_.clear();
    output_infos_.clear();
    output_tensors_.clear();

    auto load_port_info = [this](ov_output_const_port_t* port,
                                 const std::string& fallback_name,
                                 TensorInfo& info) -> bool {
        ov_status_e status = OK;

        char* tensor_name = nullptr;
        status = api_->port_get_any_name(port, &tensor_name);
        if (status == OK && tensor_name) {
            info.name = tensor_name;
            api_->free_memory(tensor_name);
        } else {
            info.name = fallback_name;
        }

        ov_element_type_e element_type = DYNAMIC;
        status = api_->port_get_element_type(port, &element_type);
        if (status != OK || !OpenVinoToDataType(element_type, info.dtype)) {
            std::cerr << FormatStatusMessage("ov_port_get_element_type", status) << std::endl;
            return false;
        }

        ov_shape_t shape{0, nullptr};
        status = api_->const_port_get_shape(port, &shape);
        if (status != OK) {
            std::cerr << FormatStatusMessage("ov_const_port_get_shape", status) << std::endl;
            return false;
        }

        info.shape = ToTensorShape(shape);
        api_->shape_free(&shape);
        return true;
    };

    size_t input_count = 0;
    ov_status_e status = api_->compiled_model_inputs_size(compiled_model_, &input_count);
    if (status != OK) {
        std::cerr << FormatStatusMessage("ov_compiled_model_inputs_size", status) << std::endl;
        return false;
    }

    for (size_t i = 0; i < input_count; ++i) {
        ov_output_const_port_t* port = nullptr;
        status = api_->compiled_model_input_by_index(compiled_model_, i, &port);
        if (status != OK || !port) {
            std::cerr << FormatStatusMessage("ov_compiled_model_input_by_index", status)
                      << std::endl;
            return false;
        }

        TensorInfo info;
        const bool ok = load_port_info(port, "input" + std::to_string(i), info);
        api_->output_const_port_free(port);
        if (!ok) return false;
        input_infos_.push_back(std::move(info));
    }

    size_t output_count = 0;
    status = api_->compiled_model_outputs_size(compiled_model_, &output_count);
    if (status != OK) {
        std::cerr << FormatStatusMessage("ov_compiled_model_outputs_size", status)
                  << std::endl;
        return false;
    }

    for (size_t i = 0; i < output_count; ++i) {
        ov_output_const_port_t* port = nullptr;
        status = api_->compiled_model_output_by_index(compiled_model_, i, &port);
        if (status != OK || !port) {
            std::cerr << FormatStatusMessage("ov_compiled_model_output_by_index", status)
                      << std::endl;
            return false;
        }

        TensorInfo info;
        const bool ok = load_port_info(port, "output" + std::to_string(i), info);
        api_->output_const_port_free(port);
        if (!ok) return false;
        output_infos_.push_back(std::move(info));
    }

    output_tensors_.resize(output_infos_.size());
    return true;
}

bool OpenVinoEngine::LoadOutputTensors() {
    output_tensors_.assign(output_infos_.size(), TensorBuffer{});

    for (size_t i = 0; i < output_infos_.size(); ++i) {
        ov_tensor_t* output_tensor = nullptr;
        ov_status_e status =
            api_->infer_request_get_output_tensor_by_index(infer_request_, i, &output_tensor);
        if (status != OK || !output_tensor) {
            std::cerr << FormatStatusMessage("ov_infer_request_get_output_tensor_by_index", status)
                      << std::endl;
            return false;
        }

        ov_element_type_e element_type = DYNAMIC;
        status = api_->tensor_get_element_type(output_tensor, &element_type);
        if (status != OK) {
            api_->tensor_free(output_tensor);
            std::cerr << FormatStatusMessage("ov_tensor_get_element_type", status)
                      << std::endl;
            return false;
        }

        DataType dtype = DataType::kFloat32;
        if (!OpenVinoToDataType(element_type, dtype)) {
            api_->tensor_free(output_tensor);
            std::cerr << "[OpenVINO] unsupported output element type: " << element_type
                      << std::endl;
            return false;
        }

        ov_shape_t shape{0, nullptr};
        status = api_->tensor_get_shape(output_tensor, &shape);
        if (status != OK) {
            api_->tensor_free(output_tensor);
            std::cerr << FormatStatusMessage("ov_tensor_get_shape", status) << std::endl;
            return false;
        }

        size_t byte_size = 0;
        status = api_->tensor_get_byte_size(output_tensor, &byte_size);
        if (status != OK) {
            api_->shape_free(&shape);
            api_->tensor_free(output_tensor);
            std::cerr << FormatStatusMessage("ov_tensor_get_byte_size", status) << std::endl;
            return false;
        }

        void* data = nullptr;
        status = api_->tensor_data(output_tensor, &data);
        if (status != OK || (!data && byte_size > 0)) {
            api_->shape_free(&shape);
            api_->tensor_free(output_tensor);
            std::cerr << FormatStatusMessage("ov_tensor_data", status) << std::endl;
            return false;
        }

        TensorBuffer tensor;
        tensor.name = output_infos_[i].name;
        tensor.dtype = dtype;
        tensor.shape = ToTensorShape(shape);
        tensor.bytes.resize(byte_size);
        if (byte_size > 0) {
            std::memcpy(tensor.bytes.data(), data, byte_size);
        }

        output_infos_[i].dtype = dtype;
        output_infos_[i].shape = tensor.shape;
        output_tensors_[i] = std::move(tensor);

        api_->shape_free(&shape);
        api_->tensor_free(output_tensor);
    }

    return true;
}

void OpenVinoEngine::ResetCompiledState() {
    output_tensors_.clear();
    input_infos_.clear();
    output_infos_.clear();
    active_device_.clear();

    if (infer_request_ && api_ && api_->infer_request_free) {
        api_->infer_request_free(infer_request_);
    }
    infer_request_ = nullptr;

    if (compiled_model_ && api_ && api_->compiled_model_free) {
        api_->compiled_model_free(compiled_model_);
    }
    compiled_model_ = nullptr;
}

void OpenVinoEngine::ResetRuntime() {
    ResetCompiledState();

    if (model_ && api_ && api_->model_free) {
        api_->model_free(model_);
    }
    model_ = nullptr;

    if (core_ && api_ && api_->core_free) {
        api_->core_free(core_);
    }
    core_ = nullptr;

    initialized_ = false;
    using_openvino_ = false;
    input_tensor_ = TensorBuffer{};

    if (api_ && api_->shutdown) {
        api_->shutdown();
    }

    if (runtime_library_) {
        UnloadDynamicLibrary(runtime_library_);
    }
    runtime_library_ = nullptr;
    api_.reset();
}

bool OpenVinoEngine::AppendDirectoryToSearchPath(const std::string& directory) {
    if (directory.empty()) return false;

#if defined(_WIN32)
    DWORD required = GetEnvironmentVariableA("PATH", nullptr, 0);
    std::string current;
    if (required > 0) {
        current.resize(required - 1);
        GetEnvironmentVariableA("PATH", current.data(), required);
    }
    if (current.find(directory) != std::string::npos) return true;

    const std::string updated = current.empty()
                                    ? directory
                                    : directory + std::string(1, kEnvPathSeparator) + current;
    return SetEnvironmentVariableA("PATH", updated.c_str()) != 0;
#else
    const char* existing = std::getenv("PATH");
    const std::string current = existing ? existing : "";
    if (current.find(directory) != std::string::npos) return true;

    const std::string updated = current.empty()
                                    ? directory
                                    : directory + std::string(1, kEnvPathSeparator) + current;
    return setenv("PATH", updated.c_str(), 1) == 0;
#endif
}

std::vector<std::string> OpenVinoEngine::GetRuntimeSearchDirectories() const {
    std::vector<std::string> directories;
    std::unordered_set<std::string> seen;

    auto append_directory = [&](const fs::path& path) {
        if (path.empty() || !fs::exists(path) || !fs::is_directory(path)) return;
        const std::string normalized = path.lexically_normal().string();
        if (seen.insert(normalized).second) {
            directories.push_back(normalized);
        }
    };

    auto append_root = [&](const std::string& value) {
        if (value.empty()) return;

        const fs::path root(value);
        append_directory(root);
        append_directory(root / "runtime" / "bin" / "intel64" / "Release");
        append_directory(root / "runtime" / "bin" / "intel64" / "Debug");
        append_directory(root / "runtime" / "bin");
        append_directory(root / "bin");
        append_directory(root / "runtime" / "3rdparty" / "tbb" / "bin");
    };

    append_root(GetStringOption("runtime_dir", ""));
    append_root(GetStringOption("openvino_root", ""));

    if (const char* value = std::getenv("INTEL_OPENVINO_DIR")) {
        append_root(value);
    }
    if (const char* value = std::getenv("OpenVINO_DIR")) {
        append_root(value);
    }

    if (const char* value = std::getenv("OPENVINO_LIB_PATHS")) {
        for (const auto& path : SplitPaths(value, kEnvPathSeparator)) {
            append_directory(path);
        }
    }

    return directories;
}

std::string OpenVinoEngine::NormalizeDeviceName(const std::string& value) const {
    const std::string lower = ToLower(value);
    if (lower.empty() || lower == "cpu") return "CPU";
    if (lower == "gpu" || lower == "opencl" || lower == "opencl_fp16") return "GPU";
    if (lower == "npu") return "NPU";
    if (lower == "auto") return "AUTO";
    return ToUpper(value);
}

bool OpenVinoEngine::GetBoolOption(const std::string& key, bool default_value) const {
    const std::string value = ToLower(GetStringOption(key, default_value ? "true" : "false"));
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

std::string OpenVinoEngine::GetStringOption(const std::string& key,
                                            const std::string& default_value) const {
    for (const auto& option : config_.options) {
        if (option.first == key) return option.second;
    }
    return default_value;
}

std::string OpenVinoEngine::FormatStatusMessage(const char* operation, int status) const {
    std::ostringstream oss;
    oss << "[OpenVINO] " << operation << " failed";
    if (api_ && api_->get_error_info) {
        oss << " status=" << status << " (" << api_->get_error_info(static_cast<ov_status_e>(status))
            << ")";
    } else {
        oss << " status=" << status;
    }
    if (api_ && api_->get_last_err_msg) {
        const char* message = api_->get_last_err_msg();
        if (message && std::strlen(message) > 0) {
            oss << " message=" << message;
        }
    }
    return oss.str();
}

EDGEX_REGISTER_BACKEND(BackendType::kOpenVINO, OpenVinoEngine);

}  // namespace edgex
