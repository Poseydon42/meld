namespace gpu {
    
[vk::binding(0, 0)]
[format("rgba32f")]
Texture2D g_Input;

[vk::binding(1, 0)]
[format("bgra8")]
RWTexture2D g_Output;

[vk::binding(2, 0)]
SamplerState g_Sampler;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID) {
    var outCoords = threadId.xy;
    uint2 outDimensions;
    g_Output.GetDimensions(outDimensions.x, outDimensions.y);

    if (outCoords.x >= outDimensions.x || outCoords.y >= outDimensions.y)
        return;

    var uv = (float2)outCoords / (float2)outDimensions;
    var color = g_Input.SampleLevel(g_Sampler, uv, 0.0);
    g_Output[outCoords] = color;
}

}
