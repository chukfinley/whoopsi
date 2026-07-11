package com.whoopcapture.db

import androidx.room.Entity
import androidx.room.Index
import androidx.room.PrimaryKey

/**
 * Stores every raw AA01 BLE packet received from the strap,
 * regardless of packet type (0x2F sensor, 0x31 event, 0x32 console, etc.).
 * This ensures no data is ever lost — even undecoded or unknown packet types
 * are preserved for later offline analysis.
 */
@Entity(
    tableName = "raw_packets",
    indices = [Index(value = ["capturedAt", "packetType"])]
)
data class RawPacket(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val capturedAt: Long = System.currentTimeMillis(),
    /** Characteristic UUID prefix (e.g. "fd4b0003", "fd4b0005") */
    val characteristic: String,
    /** AA01 inner payload type byte (0x2F, 0x31, 0x32, etc.), or -1 if not AA01 */
    val packetType: Int,
    /** Total raw packet size in bytes */
    val packetSize: Int,
    /** Full raw packet as hex string (complete AA01 frame including header + CRC) */
    val rawHex: String,
)
