#pragma once
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include "gguf.hpp"

namespace q35 {

#define VK_CHECK(call) do { \
    VkResult _r = (call); \
    if (_r != VK_SUCCESS) { \
        throw std::runtime_error(std::string("Vulkan error ") + std::to_string((int)_r) + " at " #call); \
    } \
} while (0)

struct KvGrowError : std::runtime_error { using std::runtime_error::runtime_error; };

struct VkBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct MatvecPC {
    uint32_t M;
    uint32_t K;
    uint32_t w_off;
    float scale;
    uint32_t add_mode;
};

struct FusedSwigluPC {
    uint32_t M;
    uint32_t K;
    uint32_t wg_off;
    uint32_t wu_off;
    uint32_t y_off;
};

struct VkBackend {
#ifdef _WIN32
    HMODULE vk_dll = nullptr;
#endif
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 vkGetPhysicalDeviceMemoryProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkCreateDevice vkCreateDevice = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory = nullptr;
    PFN_vkFreeMemory vkFreeMemory = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
    PFN_vkMapMemory vkMapMemory = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch = nullptr;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
    PFN_vkCmdUpdateBuffer vkCmdUpdateBuffer = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
    PFN_vkCreateFence vkCreateFence = nullptr;
    PFN_vkDestroyFence vkDestroyFence = nullptr;
    PFN_vkWaitForFences vkWaitForFences = nullptr;
    PFN_vkResetFences vkResetFences = nullptr;
    PFN_vkCreateQueryPool vkCreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool vkDestroyQueryPool = nullptr;
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp = nullptr;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2 = nullptr;
    bool has_host_sync = false;
    bool has_sg32 = false;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_fused = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_fused = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkDescriptorSet batch_dsets[32]{};
    VkDescriptorSet batch_fused_dsets[16]{};
    uint32_t batch_dset_idx = 0;
    uint32_t batch_fused_idx = 0;
    size_t staging_cursor = 0;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmds[2]{};
    VkFence fences[2]{};
    bool in_flight[2]{};
    uint32_t cur = 0;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    static constexpr uint32_t kSlotQueries = 2048;
    std::unordered_map<uint32_t, VkPipeline> pipelines;
    std::unordered_map<uint32_t, VkPipeline> fused_pipelines;
    std::unordered_map<std::string, VkPipeline> op_pipes;
    VkBuf staging;
    VkBuf buf_x;
    VkBuf buf_y;
    VkBuf buf_mid;
    VkDeviceSize vram_allocated = 0;
    VkDeviceSize vram_limit_bytes = 6500ULL * 1024 * 1024;
    double total_gpu_ms = 0.0;
    uint32_t prof_slot[2] = {2, 2};
    std::vector<VkPipeline> prof_pipes[2];
    std::unordered_map<VkPipeline, double> prof_ms;
    uint64_t prof_batches = 0;
    bool prof_active = (getenv("QWENVK_PROF") != nullptr);
    uint64_t total_dispatches = 0;
    uint64_t total_submits = 0;
    void init(const std::string& shader_dir, uint64_t vram_limit_mb) {
        vram_limit_bytes = vram_limit_mb * 1024ULL * 1024ULL;
#ifdef _WIN32
        vk_dll = LoadLibraryA("vulkan-1.dll");
        if (!vk_dll) throw std::runtime_error("Failed to load vulkan-1.dll");
        vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(vk_dll, "vkGetInstanceProcAddr");
#endif
        if (!vkGetInstanceProcAddr) throw std::runtime_error("Missing vkGetInstanceProcAddr");

        vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(nullptr, "vkCreateInstance");

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "qwen35vk";
        app.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

        auto load = [&](const char* name) {
            void* p = (void*)vkGetInstanceProcAddr(instance, name);
            if (!p) throw std::runtime_error(std::string("Missing Vulkan symbol: ") + name);
            return p;
        };
        #define LOAD_VK(fn) fn = (PFN_##fn)load(#fn)
        LOAD_VK(vkDestroyInstance);
        LOAD_VK(vkEnumeratePhysicalDevices);
        LOAD_VK(vkEnumerateDeviceExtensionProperties);
        LOAD_VK(vkGetPhysicalDeviceProperties);
        LOAD_VK(vkGetPhysicalDeviceProperties2);
        LOAD_VK(vkGetPhysicalDeviceMemoryProperties);
        LOAD_VK(vkGetPhysicalDeviceMemoryProperties2);
        LOAD_VK(vkGetPhysicalDeviceFeatures2);
        LOAD_VK(vkGetPhysicalDeviceQueueFamilyProperties);
        LOAD_VK(vkCreateDevice);
        LOAD_VK(vkDestroyDevice);
        LOAD_VK(vkGetDeviceQueue);
        LOAD_VK(vkCreateBuffer);
        LOAD_VK(vkDestroyBuffer);
        LOAD_VK(vkGetBufferMemoryRequirements);
        LOAD_VK(vkAllocateMemory);
        LOAD_VK(vkFreeMemory);
        LOAD_VK(vkBindBufferMemory);
        LOAD_VK(vkMapMemory);
        LOAD_VK(vkUnmapMemory);
        LOAD_VK(vkCreateShaderModule);
        LOAD_VK(vkDestroyShaderModule);
        LOAD_VK(vkCreateDescriptorSetLayout);
        LOAD_VK(vkDestroyDescriptorSetLayout);
        LOAD_VK(vkCreatePipelineLayout);
        LOAD_VK(vkDestroyPipelineLayout);
        LOAD_VK(vkCreateComputePipelines);
        LOAD_VK(vkDestroyPipeline);
        LOAD_VK(vkCreateDescriptorPool);
        LOAD_VK(vkDestroyDescriptorPool);
        LOAD_VK(vkAllocateDescriptorSets);
        LOAD_VK(vkUpdateDescriptorSets);
        LOAD_VK(vkCreateCommandPool);
        LOAD_VK(vkDestroyCommandPool);
        LOAD_VK(vkAllocateCommandBuffers);
        LOAD_VK(vkBeginCommandBuffer);
        LOAD_VK(vkEndCommandBuffer);
        LOAD_VK(vkResetCommandBuffer);
        LOAD_VK(vkCmdBindPipeline);
        LOAD_VK(vkCmdBindDescriptorSets);
        LOAD_VK(vkCmdPushConstants);
        LOAD_VK(vkCmdDispatch);
        LOAD_VK(vkCmdCopyBuffer);
        LOAD_VK(vkCmdUpdateBuffer);
        LOAD_VK(vkCmdPipelineBarrier);
        LOAD_VK(vkQueueSubmit);
        LOAD_VK(vkQueueWaitIdle);
        LOAD_VK(vkCreateFence);
        LOAD_VK(vkDestroyFence);
        LOAD_VK(vkWaitForFences);
        LOAD_VK(vkResetFences);
        LOAD_VK(vkCreateQueryPool);
        LOAD_VK(vkDestroyQueryPool);
        LOAD_VK(vkCmdResetQueryPool);
        LOAD_VK(vkCmdWriteTimestamp);
        LOAD_VK(vkGetQueryPoolResults);
        #undef LOAD_VK

        uint32_t dev_cnt = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_cnt, nullptr));
        if (dev_cnt == 0) throw std::runtime_error("No Vulkan devices found");
        std::vector<VkPhysicalDevice> devs(dev_cnt);
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_cnt, devs.data()));

        phys = devs[0];
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = d; break; }
        }
        vkGetPhysicalDeviceProperties(phys, &props);
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        uint32_t qf_cnt = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_cnt, qfs.data());
        for (uint32_t i = 0; i < qf_cnt; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queue_family = i; break; }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        uint32_t ext_cnt = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> exts(ext_cnt);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, exts.data());
        bool has_idot = false, has_coh = false, has_sgc = false;
        for (auto& e : exts) {
            if (std::string(e.extensionName) == VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) has_idot = true;
            if (std::string(e.extensionName) == VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME) has_coh = true;
            if (std::string(e.extensionName) == VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) has_sgc = true;
        }
        if (!has_idot) throw std::runtime_error("GPU lacks VK_KHR_shader_integer_dot_product (needed by MoE int8 kernels)");
        std::vector<const char*> dev_exts{VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME};
        VkPhysicalDeviceShaderIntegerDotProductFeatures idot{};
        idot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        idot.shaderIntegerDotProduct = VK_TRUE;
        VkPhysicalDeviceCoherentMemoryFeaturesAMD cohf{};
        cohf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD;
        VkPhysicalDeviceVulkanMemoryModelFeatures vmm{};
        vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
        vmm.pNext = &cohf;
        if (has_coh) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &vmm;
            vkGetPhysicalDeviceFeatures2(phys, &f2);
            has_host_sync = cohf.deviceCoherentMemory && vmm.vulkanMemoryModel && vmm.vulkanMemoryModelDeviceScope;
        }
        if (has_host_sync) {
            idot.pNext = &vmm;
            dev_exts.push_back(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
        }
        VkPhysicalDeviceSubgroupSizeControlFeatures sgcf{};
        sgcf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        if (has_sgc) {
            VkPhysicalDeviceSubgroupSizeControlProperties sgcp{};
            sgcp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &sgcp;
            vkGetPhysicalDeviceProperties2(phys, &p2);
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &sgcf;
            vkGetPhysicalDeviceFeatures2(phys, &f2);
            has_sg32 = sgcf.subgroupSizeControl && sgcp.minSubgroupSize <= 32u && sgcp.maxSubgroupSize >= 32u &&
                       (sgcp.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        }
        if (has_sg32) {
            sgcf.pNext = idot.pNext;
            idot.pNext = &sgcf;
            dev_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        }

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &idot;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t)dev_exts.size();
        dci.ppEnabledExtensionNames = dev_exts.data();
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        vkGetDeviceQueue(device, queue_family, 0, &queue);

        VkDescriptorSetLayoutBinding binds[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3;
        dslci.pBindings = binds;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl));

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 64;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &pipe_layout));

        VkDescriptorSetLayoutBinding fbinds[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            fbinds[i].binding = i;
            fbinds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            fbinds[i].descriptorCount = 1;
            fbinds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo fdslci{};
        fdslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        fdslci.bindingCount = 4;
        fdslci.pBindings = fbinds;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &fdslci, nullptr, &dsl_fused));

        VkPushConstantRange fpcr{};
        fpcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        fpcr.offset = 0;
        fpcr.size = 64;
        VkPipelineLayoutCreateInfo fplci{};
        fplci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        fplci.setLayoutCount = 1;
        fplci.pSetLayouts = &dsl_fused;
        fplci.pushConstantRangeCount = 1;
        fplci.pPushConstantRanges = &fpcr;
        VK_CHECK(vkCreatePipelineLayout(device, &fplci, nullptr, &pipe_layout_fused));

        VkDescriptorPoolSize dps{};
        dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dps.descriptorCount = 16384;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 4096;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool));

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &desc_set));

        VkDescriptorSetLayout mv_layouts[32];
        for (int i = 0; i < 32; ++i) mv_layouts[i] = dsl;
        dsai.descriptorSetCount = 32;
        dsai.pSetLayouts = mv_layouts;
        VK_CHECK(vkAllocateDescriptorSets(device, &dsai, batch_dsets));

        VkDescriptorSetLayout f_layouts[16];
        for (int i = 0; i < 16; ++i) f_layouts[i] = dsl_fused;
        dsai.descriptorSetCount = 16;
        dsai.pSetLayouts = f_layouts;
        VK_CHECK(vkAllocateDescriptorSets(device, &dsai, batch_fused_dsets));

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool));

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 2;
        VK_CHECK(vkAllocateCommandBuffers(device, &cbai, cmds));

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        for (auto& f : fences) VK_CHECK(vkCreateFence(device, &fci, nullptr, &f));
        cmd = cmds[0];
        fence = fences[0];

        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 4096;
        VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &query_pool));

        load_pipeline((uint32_t)GgmlType::F32,   shader_dir + "/matvec_f32.spv");
        load_pipeline((uint32_t)GgmlType::Q8_0,  shader_dir + "/matvec_q8_0.spv");
        load_pipeline((uint32_t)GgmlType::Q4_K,  shader_dir + "/matvec_q4_k.spv");
        load_pipeline((uint32_t)GgmlType::Q5_K,  shader_dir + "/matvec_q5_k.spv");
        load_pipeline((uint32_t)GgmlType::Q6_K,  shader_dir + "/matvec_q6_k.spv");
        load_pipeline((uint32_t)GgmlType::IQ3_S, shader_dir + "/matvec_iq3_s.spv");
        load_pipeline((uint32_t)GgmlType::Q8_0,  shader_dir + "/fused_swiglu_q8_0.spv", true);
        load_pipeline((uint32_t)GgmlType::Q4_K,  shader_dir + "/fused_swiglu_q4_k.spv", true);
        load_pipeline((uint32_t)GgmlType::IQ3_S, shader_dir + "/fused_swiglu_iq3_s.spv", true);
        auto try_op = [&](const std::string& name, bool is4, uint32_t subgroup = 0) {
            std::ifstream tf(shader_dir + "/" + name + ".spv", std::ios::binary);
            if (tf.good()) op_pipes[name] = load_spv_pipe(shader_dir + "/" + name + ".spv", is4 ? pipe_layout_fused : pipe_layout, subgroup);
        };
        try_op("op_rmsnorm", false);
        try_op("op_add", false);
        try_op("op_conv1d_silu", true);
        try_op("op_gdn_step", true);
        try_op("op_full_attn", true);
        try_op("op_full_attn_f16", true);
        try_op("op_full_attn_merge", true);
        try_op("op_router_topk", true);
        if (has_host_sync) try_op("moe_hostsync", true);
        try_op("routed_swiglu_iq3_s", true);
        try_op("routed_down_q4_k", true);
        try_op("routed_down_iq3_s", true);
        try_op("routed_swiglu_iq3_xxs", true);
        try_op("routed_swiglu_iq4_xs", true);
        try_op("routed_down_iq4_xs", true);
        try_op("matvec_q4_fast", false);
        try_op("op_argmax", false);
        try_op("gemm_q4_i8", false);
        try_op("quant_x_q8", false);
        try_op("gemm_i8_q8_0", false);
        try_op("matvec_bf16", false);
        try_op("q4_hc_norm", false);
        try_op("q4_hc_lo", false);
        try_op("q4_hc_coll", false);
        try_op("q4_hc_comb", false);
        try_op("q4_ple_step", true);
        try_op("op_gdn_step_q4", true);
        try_op("gemm_i8_q4_k", false);
        try_op("gemm_i8_iq3_s", false);
        try_op("gemm_i8_q6_k", false);
        try_op("swiglu_i8_q8_0", true);
        try_op("swiglu_i8_q4_k", true);
        try_op("gemm_f32", false);
        try_op("gemm_q8_0", false);
        try_op("gemm_q4_k", false);
        try_op("gemm_q5_k", false);
        try_op("gemm_q6_k", false);
        try_op("gemm_iq3_s", false);
        try_op("gemm_swiglu_q8_0", true);
        try_op("gemm_swiglu_q4_k", true);
        try_op("op_conv1d_silu_batch", true);
        try_op("op_gdn_step_batch", true);
        try_op("op_gdn_prep_batch", true);
        try_op("op_gdn_out_batch", true);
        try_op("op_full_attn_kv_write", true);
        try_op("op_full_attn_batch", true, 32u);
        try_op("routed_swiglu_iq3_s_batch", true);
        try_op("moe_prep_q8", true);
        try_op("moe_quant_act", true);
        try_op("routed_down_q4_k_batch", true);
        try_op("routed_down_iq3_s_batch", true);
        try_op("routed_swiglu_iq3_xxs_batch", true);
        try_op("routed_swiglu_iq4_xs_batch", true);
        try_op("routed_down_iq4_xs_batch", true);
        try_op("hc_norm", false);
        try_op("hc_down_split_q8p", false);
        try_op("hc_down_reduce", false);
        try_op("hc_upmix_q8p", true);
        try_op("hc_combine", false);
        try_op("hc_down_batch_split_q8p", false);
        try_op("hc_down_batch_q8p", false);
        try_op("hc_collect", false);
        try_op("q4b_plekv", true);
        try_op("q4b_plekv_exact", true);
        try_op("q4b_ple_step_exact", true);
    try_op("q4b_ple_gate", true);
        try_op("q4b_ple_conv", true);
        try_op("q4b_gdn_prep", true);
        try_op("q4b_gdn_out", true);
        try_op("op_reduce_routed", false);
        try_op("qsa_kv_write", true);
        try_op("qsa_pool_write", true);
        try_op("qsa_tail_write", true);
        try_op("qsa_index_query", true);
        try_op("qsa_score", true);
        try_op("qsa_topk", true);
        try_op("qsa_sparse_attn_part", true);
        try_op("qsa_sparse_attn_merge", true);
        try_op("qsa_q_prep", true);
        try_op("qsa_attn_tile", true);
        auto try_create = [&](VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags pref, VkMemoryPropertyFlags fallback, bool count) {
            try { return create_buffer(sz, usage, pref, count); }
            catch (...) { return create_buffer(sz, usage, fallback, count); }
        };
        staging = try_create(64ULL * 1024 * 1024,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
        buf_x = try_create(4ULL * 1024 * 1024,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
        buf_y = try_create(4ULL * 1024 * 1024,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false);
        buf_mid = create_buffer(4ULL * 1024 * 1024,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    }

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & req) == req)
                return i;
        }
        throw std::runtime_error("No matching Vulkan memory type");
    }

    VkBuf create_buffer(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags, bool count_vram = true) {
        if (count_vram && (vram_allocated + sz > vram_limit_bytes)) {
            throw std::runtime_error("VRAM limit exceeded");
        }
        VkBuf b{};
        b.size = (sz + 15) & ~15ULL;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = b.size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &b.buffer));

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device, b.buffer, &mr);

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem_type(mr.memoryTypeBits, flags);
        try { VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &b.memory)); }
        catch (...) { vkDestroyBuffer(device, b.buffer, nullptr); throw; }
        VK_CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));

        if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            VK_CHECK(vkMapMemory(device, b.memory, 0, b.size, 0, &b.mapped));
        }
        if (count_vram) vram_allocated += mr.size;
        return b;
    }

    void destroy_buffer(VkBuf& b, bool count_vram = false) {
        if (b.mapped) { vkUnmapMemory(device, b.memory); b.mapped = nullptr; }
        if (b.buffer) { vkDestroyBuffer(device, b.buffer, nullptr); b.buffer = VK_NULL_HANDLE; }
        if (b.memory) { vkFreeMemory(device, b.memory, nullptr); b.memory = VK_NULL_HANDLE; }
        if (count_vram && vram_allocated >= b.size) vram_allocated -= b.size;
        b.size = 0;
    }

    VkBuf upload_device_buffer(const void* src, size_t bytes) {
        VkBuf dst = create_buffer(bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        upload_to_offset(dst, 0, src, bytes);
        return dst;
    }

    void upload_to_offset(const VkBuf& dst, size_t dst_off, const void* src, size_t bytes) {
        drain();
        const uint8_t* p = (const uint8_t*)src;
        size_t done = 0;
        while (done < bytes) {
            size_t chunk = std::min(bytes - done, (size_t)staging.size);
            std::memcpy(staging.mapped, p + done, chunk);

            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

            VkBufferCopy cp{0, dst_off + done, chunk};
            vkCmdCopyBuffer(cmd, staging.buffer, dst.buffer, 1, &cp);
            VK_CHECK(vkEndCommandBuffer(cmd));

            VK_CHECK(vkResetFences(device, 1, &fence));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
            done += chunk;
        }
    }
    void download_from_offset(const VkBuf& src, size_t src_off, void* dst, size_t bytes) {
        drain();
        uint8_t* p = (uint8_t*)dst;
        size_t done = 0;
        while (done < bytes) {
            size_t chunk = std::min(bytes - done, (size_t)staging.size);
            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            VkBufferCopy cp{src_off + done, 0, chunk};
            vkCmdCopyBuffer(cmd, src.buffer, staging.buffer, 1, &cp);
            VK_CHECK(vkEndCommandBuffer(cmd));
            VK_CHECK(vkResetFences(device, 1, &fence));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
            std::memcpy(p + done, staging.mapped, chunk);
            done += chunk;
        }
    }

    void copy_device_buffer(const VkBuf& src, const VkBuf& dst, const std::vector<VkBufferCopy>& regions) {
        if (regions.empty()) return;
        drain();
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, (uint32_t)regions.size(), regions.data());
        VK_CHECK(vkEndCommandBuffer(cmd));
        VK_CHECK(vkResetFences(device, 1, &fence));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    void update_ds_binding(VkDescriptorSet ds, uint32_t binding, const VkBuf& buf, VkDeviceSize off = 0) {
        VkDescriptorBufferInfo bi{buf.buffer, off, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = ds;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
    }


    void matvec(GgmlType type, const VkBuf& w_buf, uint32_t w_off_bytes,
                const float* x, float* y, uint32_t M, uint32_t K,
                float scale = 1.0f, bool add = false) {
        std::memcpy(buf_x.mapped, x, K * sizeof(float));
        if (add) std::memcpy(buf_y.mapped, y, M * sizeof(float));

        VkDescriptorBufferInfo bi_w{w_buf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_x{buf_x.buffer, 0, K * sizeof(float)};
        VkDescriptorBufferInfo bi_y{buf_y.buffer, 0, M * sizeof(float)};
        VkWriteDescriptorSet writes[3]{};
        for (int i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        writes[0].pBufferInfo = &bi_w;
        writes[1].pBufferInfo = &bi_x;
        writes[2].pBufferInfo = &bi_y;
        vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

        drain();
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &cbi));

        vkCmdResetQueryPool(cmd, query_pool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);

        VkPipeline pipe = pipelines.at((uint32_t)type);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &desc_set, 0, nullptr);

        MatvecPC pc{};
        pc.M = M;
        pc.K = K;
        pc.w_off = (type == GgmlType::F32) ? (w_off_bytes / 4) : w_off_bytes;
        pc.scale = scale;
        pc.add_mode = add ? 1u : 0u;
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (M + 3u) / 4u, 1, 1);

        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VK_CHECK(vkResetFences(device, 1, &fence));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));

        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(device, query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            total_gpu_ms += double(ts[1] - ts[0]) * double(props.limits.timestampPeriod) * 1e-6;
        }
        total_dispatches++;
        total_submits++;
        std::memcpy(y, buf_y.mapped, M * sizeof(float));
    }

    static size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

    void begin_batch() {
        if (in_flight[cur]) wait_slot(cur);
        batch_dset_idx = 0;
        batch_fused_idx = 0;
        staging_cursor = 0;
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &cbi));
        cmd_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        vkCmdResetQueryPool(cmd, query_pool, cur * kSlotQueries, kSlotQueries);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, cur * kSlotQueries);
        prof_slot[cur] = 2;
        prof_pipes[cur].clear();
    }

    void cmd_barrier(VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VkAccessFlags src_acc = VK_ACCESS_SHADER_WRITE_BIT,
                     VkAccessFlags dst_acc = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = src_acc;
        mb.dstAccessMask = dst_acc;
        vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void cmd_copy_staged(const VkBuf& dst, size_t dst_off, const void* src, size_t bytes) {
        if (staging_cursor + bytes > staging.size) throw std::runtime_error("Staging overflow in batch");
        std::memcpy((uint8_t*)staging.mapped + staging_cursor, src, bytes);
        VkBufferCopy cp{staging_cursor, dst_off, bytes};
        vkCmdCopyBuffer(cmd, staging.buffer, dst.buffer, 1, &cp);
        staging_cursor = align256(staging_cursor + bytes);
    }

    void cmd_matvec(GgmlType type, const VkBuf& w_buf, uint32_t w_off_bytes,
                    const VkBuf& x_buf, size_t x_off_bytes,
                    const VkBuf& y_buf, size_t y_off_bytes,
                    uint32_t M, uint32_t K, float scale = 1.0f, bool add = false) {
        VkDescriptorSet ds = batch_dsets[batch_dset_idx++];
        VkDescriptorBufferInfo bi_w{w_buf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_x{x_buf.buffer, x_off_bytes, K * sizeof(float)};
        VkDescriptorBufferInfo bi_y{y_buf.buffer, y_off_bytes, M * sizeof(float)};
        VkWriteDescriptorSet writes[3]{};
        for (int i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        writes[0].pBufferInfo = &bi_w;
        writes[1].pBufferInfo = &bi_x;
        writes[2].pBufferInfo = &bi_y;
        vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.at((uint32_t)type));
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &ds, 0, nullptr);
        MatvecPC pc{};
        pc.M = M;
        pc.K = K;
        pc.w_off = (type == GgmlType::F32) ? (w_off_bytes / 4) : w_off_bytes;
        pc.scale = scale;
        pc.add_mode = add ? 1u : 0u;
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (M + 3u) / 4u, 1, 1);
        total_dispatches++;
    }

    void cmd_fused_swiglu(GgmlType type,
                          const VkBuf& wg_buf, uint32_t wg_off_bytes,
                          const VkBuf& wu_buf, uint32_t wu_off_bytes,
                          const VkBuf& x_buf, size_t x_off_bytes,
                          const VkBuf& y_buf, size_t y_off_bytes,
                          uint32_t M, uint32_t K) {
        VkDescriptorSet ds = batch_fused_dsets[batch_fused_idx++];
        VkDescriptorBufferInfo bi_wg{wg_buf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_wu{wu_buf.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_x{x_buf.buffer, x_off_bytes, K * sizeof(float)};
        VkDescriptorBufferInfo bi_y{y_buf.buffer, y_off_bytes, M * sizeof(float)};
        VkWriteDescriptorSet writes[4]{};
        for (int i = 0; i < 4; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        writes[0].pBufferInfo = &bi_wg;
        writes[1].pBufferInfo = &bi_wu;
        writes[2].pBufferInfo = &bi_x;
        writes[3].pBufferInfo = &bi_y;
        vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fused_pipelines.at((uint32_t)type));
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_fused, 0, 1, &ds, 0, nullptr);
        FusedSwigluPC pc{M, K, wg_off_bytes, wu_off_bytes, 0u};
        vkCmdPushConstants(cmd, pipe_layout_fused, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, M, 1, 1);
        total_dispatches++;
    }

    void submit_batch() {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, cur * kSlotQueries + 1u);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VK_CHECK(vkResetFences(device, 1, &fence));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        in_flight[cur] = true;
        total_submits++;
    }

    uint32_t submit_async() {
        submit_batch();
        const uint32_t s = cur;
        cur ^= 1u;
        cmd = cmds[cur];
        fence = fences[cur];
        return s;
    }

    void wait_batch() { wait_slot(cur); }

    void drain() {
        for (uint32_t s = 0; s < 2u; ++s) wait_slot(s);
    }

    void wait_slot(uint32_t s) {
        if (!in_flight[s]) return;
        VK_CHECK(vkWaitForFences(device, 1, &fences[s], VK_TRUE, UINT64_MAX));
        in_flight[s] = false;
        const uint32_t qb = s * kSlotQueries;
        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(device, query_pool, qb, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            total_gpu_ms += double(ts[1] - ts[0]) * double(props.limits.timestampPeriod) * 1e-6;
        }
        if (prof_active && prof_slot[s] > 2u) {
            uint32_t nq = prof_slot[s];
            std::vector<uint64_t> tsq(nq);
            if (vkGetQueryPoolResults(device, query_pool, qb, nq, nq * sizeof(uint64_t), tsq.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                double period = double(props.limits.timestampPeriod);
                for (size_t i = 0; i < prof_pipes[s].size(); ++i) {
                    uint32_t sl = 2u + (uint32_t)i * 2u;
                    prof_ms[prof_pipes[s][i]] += double(tsq[sl + 1] - tsq[sl]) * period * 1e-6;
                }
            }
            if (++prof_batches % 32u == 0u) {
                printf("[PROF] per-pipeline GPU ms after %llu batches:\n", (unsigned long long)prof_batches);
                std::vector<std::pair<double, std::string> > rows;
                for (auto& kv : prof_ms) {
                    std::string name = "?";
                    for (auto& np : op_pipes) if (np.second == kv.first) { name = np.first; break; }
                    for (auto& np : pipelines) if (np.second == kv.first) name = "matvec_type" + std::to_string(np.first);
                    for (auto& np : fused_pipelines) if (np.second == kv.first) name = "fused_swiglu_type" + std::to_string(np.first);
                    rows.push_back(std::make_pair(kv.second, name));
                }
                std::sort(rows.begin(), rows.end());
                for (auto& r : rows) printf("[PROF]   %10.1f ms  %s\n", r.first, r.second.c_str());
                fflush(stdout);
            }
        }
    }
    VkDescriptorSet alloc_ds3(const VkBuf& b0, size_t o0, const VkBuf& b1, size_t o1, const VkBuf& b2, size_t o2) {
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool, 1, &dsl};
        VK_CHECK(vkAllocateDescriptorSets(device, &ai, &ds));
        VkDescriptorBufferInfo bi[3] = {
            {b0.buffer, o0, VK_WHOLE_SIZE},
            {b1.buffer, o1, VK_WHOLE_SIZE},
            {b2.buffer, o2, VK_WHOLE_SIZE}
        };
        VkWriteDescriptorSet w[3]{};
        for (int i = 0; i < 3; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(device, 3, w, 0, nullptr);
        return ds;
    }

    VkDescriptorSet alloc_ds4(const VkBuf& b0, size_t o0, const VkBuf& b1, size_t o1,
                              const VkBuf& b2, size_t o2, const VkBuf& b3, size_t o3) {
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool, 1, &dsl_fused};
        VK_CHECK(vkAllocateDescriptorSets(device, &ai, &ds));
        VkDescriptorBufferInfo bi[4] = {
            {b0.buffer, o0, VK_WHOLE_SIZE},
            {b1.buffer, o1, VK_WHOLE_SIZE},
            {b2.buffer, o2, VK_WHOLE_SIZE},
            {b3.buffer, o3, VK_WHOLE_SIZE}
        };
        VkWriteDescriptorSet w[4]{};
        for (int i = 0; i < 4; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(device, 4, w, 0, nullptr);
        return ds;
    }

    void cmd_dispatch(VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet ds,
                      const void* pc, uint32_t pc_size, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc);
        if (prof_active && prof_slot[cur] + 2 <= kSlotQueries) {
            cmd_barrier();
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, cur * kSlotQueries + prof_slot[cur]);
            vkCmdDispatch(cmd, gx, gy, gz);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, cur * kSlotQueries + prof_slot[cur] + 1u);
            prof_pipes[cur].push_back(pipe);
            prof_slot[cur] += 2;
        } else {
            vkCmdDispatch(cmd, gx, gy, gz);
        }
        total_dispatches++;
    }

    void zero_device_buffer(const VkBuf& dst) {
        std::vector<uint8_t> zeros(std::min<size_t>(dst.size, (size_t)staging.size), 0);
        size_t done = 0;
        while (done < dst.size) {
            size_t chunk = std::min(dst.size - done, zeros.size());
            upload_to_offset(dst, done, zeros.data(), chunk);
            done += chunk;
        }
    }

    VkPhysicalDeviceMemoryBudgetPropertiesEXT query_memory_budget() const {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp2.pNext = &budget;
        vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
        return budget;
    }

    VkDeviceSize device_free_bytes() const {
        const auto budget = query_memory_budget();
        const uint32_t heap = mem_props.memoryTypes[find_mem_type(~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)].heapIndex;
        if (budget.heapBudget[heap] == 0) return ~(VkDeviceSize)0;
        return budget.heapBudget[heap] > budget.heapUsage[heap] ? budget.heapBudget[heap] - budget.heapUsage[heap] : 0;
    }

    void print_memory_budget() const {
        const auto budget = query_memory_budget();
        printf("[VK] Device: %s | Allocated VRAM: %.1f MiB / Limit %.1f MiB\n",
               props.deviceName, vram_allocated / 1048576.0, vram_limit_bytes / 1048576.0);
        for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
            if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                printf("[VK] Heap[%u] DEVICE_LOCAL: usage=%.1f MiB / budget=%.1f MiB (size=%.1f MiB)\n",
                       i, budget.heapUsage[i] / 1048576.0, budget.heapBudget[i] / 1048576.0,
                       mem_props.memoryHeaps[i].size / 1048576.0);
            }
        }
    }

private:
    VkPipeline load_spv_pipe(const std::string& spv_path, VkPipelineLayout layout, uint32_t subgroup = 0) {
        std::ifstream f(spv_path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Failed to open SPIR-V: " + spv_path);
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        std::vector<uint32_t> code(sz / 4);
        f.read((char*)code.data(), sz);

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sz;
        smci.pCode = code.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &sm));

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = layout;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{};
        rss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        rss.requiredSubgroupSize = subgroup;
        if (subgroup == 32u && has_sg32) cpci.stage.pNext = &rss;

        VkPipeline pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
        vkDestroyShaderModule(device, sm, nullptr);
        return pipe;
    }

    void load_pipeline(uint32_t key, const std::string& spv_path, bool fused = false, uint32_t subgroup = 0) {
        VkPipeline pipe = load_spv_pipe(spv_path, fused ? pipe_layout_fused : pipe_layout, subgroup);
        if (fused) fused_pipelines[key] = pipe;
        else pipelines[key] = pipe;
    }
};

}
