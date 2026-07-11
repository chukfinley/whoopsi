package com.whoopcapture.db

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface RawPacketDao {
    @Insert
    suspend fun insert(packet: RawPacket)

    @Insert
    suspend fun insertAll(packets: List<RawPacket>)

    @Query("SELECT COUNT(*) FROM raw_packets")
    suspend fun count(): Int

    @Query("SELECT COUNT(*) FROM raw_packets")
    fun countFlow(): Flow<Int>

    @Query("SELECT COUNT(*) FROM raw_packets WHERE packetType = :type")
    suspend fun countByType(type: Int): Int

    @Query("SELECT * FROM raw_packets ORDER BY id DESC LIMIT :limit")
    suspend fun getRecent(limit: Int = 100): List<RawPacket>

    @Query("SELECT * FROM raw_packets WHERE packetType = :type ORDER BY id ASC")
    suspend fun getByType(type: Int): List<RawPacket>

    @Query("DELETE FROM raw_packets")
    suspend fun deleteAll()
}
